#!/usr/bin/env python3
"""
split_database.py — Split a monolithic NEBULA database (global_flat.*) into
one index + parquet pair per dataset.

After splitting, each dataset lives in its own files:
    database/metazoa_prot.index       + database/metazoa_prot.parquet
    database/GOA_uniprot_2025.index   + database/GOA_uniprot_2025.parquet
    ...

The searcher (src/searcher.py) will automatically discover and search all
*.index / *.parquet pairs in the database directory.

Once you have verified the split output, you can safely delete global_flat.*:
    rm database/global_flat.index database/global_flat.parquet

Usage
-----
python split_database.py --database database/

# Dry run (report what would be created, do not write):
python split_database.py --database database/ --dry-run

# Delete global_flat.* automatically after successful split:
python split_database.py --database database/ --delete-original
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="split_database.py",
        description=(
            "Split a monolithic NEBULA database (global_flat.index + global_flat.parquet)\n"
            "into one index + parquet pair per dataset label.\n"
            "Requires a 'dataset' column in global_flat.parquet."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--database", "-d", required=True, metavar="DIR",
        help="NEBULA database directory containing global_flat.index and global_flat.parquet.",
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help="Print what would be done without writing any files.",
    )
    p.add_argument(
        "--delete-original", action="store_true",
        help="Delete global_flat.index and global_flat.parquet after a successful split.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    try:
        import faiss
    except ImportError:
        sys.exit("[ERROR] 'faiss' not found. Install with: conda install -c pytorch faiss-cpu")

    db_dir = Path(args.database)
    index_path = db_dir / "global_flat.index"
    meta_path = db_dir / "global_flat.parquet"

    for p in (index_path, meta_path):
        if not p.is_file():
            sys.exit(f"[ERROR] Not found: {p}")

    # ------------------------------------------------------------------ #
    # 1. Load metadata
    # ------------------------------------------------------------------ #
    print(f"[INFO] Loading metadata from {meta_path} …", flush=True)
    meta = pd.read_parquet(meta_path)
    print(f"[INFO] {len(meta):,} rows loaded.", flush=True)

    if "dataset" not in meta.columns:
        sys.exit(
            "[ERROR] global_flat.parquet has no 'dataset' column.\n"
            "  Run add_embeddings_to_database.py first to populate this column."
        )

    datasets = meta["dataset"].unique().tolist()
    print(f"[INFO] Datasets found: {datasets}", flush=True)

    for ds in datasets:
        out_index = db_dir / f"{ds}.index"
        out_parquet = db_dir / f"{ds}.parquet"
        mask = meta["dataset"] == ds
        n = mask.sum()
        print(
            f"  {ds}: {n:,} proteins → {out_index.name}, {out_parquet.name}",
            flush=True,
        )
        if args.dry_run:
            continue
        if out_index.is_file() or out_parquet.is_file():
            print(
                f"  [WARNING] Output file(s) for '{ds}' already exist — skipping "
                f"(delete them first if you want to re-split).",
                flush=True,
            )

    if args.dry_run:
        print("\n[dry-run] No files written.", flush=True)
        return

    # ------------------------------------------------------------------ #
    # 2. Load the full FAISS index (memory intensive)
    # ------------------------------------------------------------------ #
    print(f"\n[INFO] Loading FAISS index from {index_path} …", flush=True)
    print(
        "[INFO] This requires loading the full index into RAM. "
        "Ensure sufficient memory is available.",
        flush=True,
    )
    index = faiss.read_index(str(index_path))
    print(f"[INFO] Index loaded — {index.ntotal:,} vectors, dim={index.d}.", flush=True)

    if index.ntotal != len(meta):
        sys.exit(
            f"[ERROR] FAISS index has {index.ntotal:,} vectors but parquet has {len(meta):,} rows. "
            "Database may be corrupted."
        )

    # ------------------------------------------------------------------ #
    # 3. Split per dataset
    # ------------------------------------------------------------------ #
    n_written = 0

    for ds in datasets:
        out_index = db_dir / f"{ds}.index"
        out_parquet = db_dir / f"{ds}.parquet"

        if out_index.is_file() or out_parquet.is_file():
            print(f"\n[INFO] Skipping '{ds}' — output files already exist.", flush=True)
            continue

        print(f"\n[INFO] Splitting dataset '{ds}' …", flush=True)

        # Row indices in the parquet (and aligned FAISS index) for this dataset
        row_indices = np.where(meta["dataset"].values == ds)[0].astype(np.int64)
        n = len(row_indices)
        print(f"  {n:,} proteins.", flush=True)

        # Reconstruct vectors for this dataset's rows.
        # Use reconstruct_n for contiguous ranges (single C-level memcpy, very fast).
        # Fall back to individual calls only for non-contiguous row_indices.
        print(f"  Reconstructing {n:,} vectors from FAISS index …", flush=True)
        start_row = int(row_indices[0])
        is_contiguous = (row_indices[-1] - row_indices[0] + 1 == n and
                         np.all(np.diff(row_indices) == 1))
        if is_contiguous:
            print(f"  Using reconstruct_n (rows {start_row}–{int(row_indices[-1])}) …", flush=True)
            vecs = np.array(index.reconstruct_n(start_row, n), dtype=np.float32)
        else:
            print(f"  Rows are non-contiguous — reconstructing individually …", flush=True)
            chunk = 100_000
            vecs_list = []
            for s in range(0, n, chunk):
                batch_ids = row_indices[s:s + chunk]
                vecs_list.append(index.reconstruct_batch(batch_ids))
            vecs = np.vstack(vecs_list).astype(np.float32)
        print(f"  Reconstructed {vecs.shape[0]:,} vectors.", flush=True)

        # Create new flat IP index
        sub_index = faiss.IndexFlatIP(index.d)
        sub_index.add(vecs)
        del vecs

        faiss.write_index(sub_index, str(out_index))
        print(f"  Written: {out_index} ({sub_index.ntotal:,} vectors)", flush=True)

        # Write parquet subset (drop 'dataset' column — it's now implicit in the filename)
        sub_meta = meta.loc[meta["dataset"] == ds].reset_index(drop=True)
        sub_meta.to_parquet(out_parquet, index=False)
        print(f"  Written: {out_parquet} ({len(sub_meta):,} rows)", flush=True)

        n_written += 1

    print(f"\n[INFO] Split complete. {n_written} dataset(s) written.", flush=True)

    # ------------------------------------------------------------------ #
    # 4. Optionally delete originals
    # ------------------------------------------------------------------ #
    if args.delete_original:
        print(
            f"\n[INFO] Deleting original files: {index_path.name}, {meta_path.name} …",
            flush=True,
        )
        index_path.unlink()
        meta_path.unlink()
        print("[INFO] Original files deleted.", flush=True)
    else:
        print(
            "\n[INFO] Original global_flat.* files have NOT been deleted.\n"
            "  Verify the split output, then delete them manually:\n"
            f"    rm {index_path}\n"
            f"    rm {meta_path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
