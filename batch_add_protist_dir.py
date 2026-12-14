#!/usr/bin/env python3
"""
batch_add_protist_dir.py — Build a NEBULA dataset from a two-level directory of
per-genome HDF5 embedding files (gopredsim / bio-embeddings format).

Expected input structure:
    input_dir/
    ├── group_1/               ← any grouping sub-directories (e.g. proteins_1, output1)
    │   ├── GENOME001/         ← one folder per genome (e.g. EP00002, ASG001)
    │   │   ├── GENOME001_prott5/
    │   │   │   ├── GENOME001_prott5_embeddings/
    │   │   │   │   └── reduced_embeddings_file.h5
    │   │   │   ├── gopredsim_GENOME001_prott5_1_bpo.txt
    │   │   │   ├── gopredsim_GENOME001_prott5_1_mfo.txt
    │   │   │   └── gopredsim_GENOME001_prott5_1_cco.txt
    │   │   └── (other files — ignored)
    │   └── GENOME002/ ...
    ├── group_2/
    └── ...

HDF5 format (bio-embeddings):
    Key: MD5 hash string
    Attribute 'original_id': real protein identifier

GO annotation files (gopredsim format):
    protein_id<TAB>GO:XXXX<TAB>score
    (one GO term per line; multiple lines per protein; bpo/mfo/cco merged)

Output (in --database directory):
    {dataset}.index    ← FAISS flat inner-product index (float32, L2-normalised)
    {dataset}.parquet  ← metadata: protein_id, genome_folder, go_terms, dataset

Repeated protein IDs: a protein is skipped only if the same protein ID was already added for the SAME genome
folder (a duplicate within one genome). The same ID in different genomes is kept, because identical conserved
sequences occur in several genomes and each genome is a separate proteome.

Usage — protist dataset:
    python batch_add_protist_dir.py \\
        --input-dir /path/to/protist_proteins \\
        --database  /path/to/NEBULA/database \\
        --dataset   protist \\
        --subdir-prefix proteins_ \\
        --genome-prefix EP

Usage — asgard dataset:
    python batch_add_protist_dir.py \\
        --input-dir /path/to/asgard \\
        --database  /path/to/NEBULA/database \\
        --dataset   asgard \\
        --subdir-prefix output \\
        --genome-prefix ASG
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_EPS = 1e-12
_H5_FILENAME = "reduced_embeddings_file.h5"
_GO_SUFFIXES = ("_bpo.txt", "_mfo.txt", "_cco.txt")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="batch_add_protist_dir.py",
        description=(
            "Build a NEBULA dataset (*.index + *.parquet) from a two-level directory\n"
            "of per-genome HDF5 embedding files (gopredsim / bio-embeddings format)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--input-dir", "-i", required=True, metavar="DIR",
        help="Root directory containing grouping sub-directories (e.g. proteins_1/, output1/).",
    )
    p.add_argument(
        "--database", "-d", required=True, metavar="DIR",
        help="NEBULA database directory. Output written as {dataset}.index and {dataset}.parquet.",
    )
    p.add_argument(
        "--dataset", required=True, metavar="NAME",
        help="Dataset label (e.g. 'protist', 'asgard'). Stored in parquet and used as output filename stem.",
    )
    p.add_argument(
        "--subdir-prefix", default="", metavar="PREFIX",
        help="Only process grouping sub-directories whose name starts with this prefix (e.g. 'proteins_', 'output'). Default: accept all sub-directories.",
    )
    p.add_argument(
        "--genome-prefix", default="", metavar="PREFIX",
        help="Only process genome folders whose name starts with this prefix (e.g. 'EP', 'ASG'). Default: accept all sub-directories.",
    )
    p.add_argument(
        "--batch-size", type=int, default=500_000, metavar="N",
        help="Vectors added to FAISS index per flush (default: 500000).",
    )
    p.add_argument(
        "--skip-go", action="store_true",
        help="Skip GO annotation files even if present.",
    )
    p.add_argument(
        "--resume", action="store_true",
        help=(
            "If {dataset}.parquet already exists, skip genome folders whose proteins are already present. "
            "Useful for resuming an interrupted run."
        ),
    )
    return p.parse_args()


def _normalize(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, _EPS)


def _read_go_files(prott5_dir: Path, genome_id: str) -> dict[str, str]:
    """
    Read and merge bpo/mfo/cco gopredsim files for one genome folder.
    Format: protein_id<TAB>GO:XXXX<TAB>score  (one GO term per line)
    Returns: {protein_id: 'GO:XXXX, GO:YYYY, ...'} (unique GO terms, sorted)
    """
    go_per_protein: dict[str, set[str]] = {}
    for suffix in _GO_SUFFIXES:
        fname = f"gopredsim_{genome_id}_prott5_1{suffix}"
        go_path = prott5_dir / fname
        if not go_path.is_file():
            continue
        with open(go_path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                go_per_protein.setdefault(parts[0], set()).add(parts[1])
    return {pid: ", ".join(sorted(terms)) for pid, terms in go_per_protein.items()}


def main() -> None:
    args = parse_args()

    try:
        import h5py
    except ImportError:
        sys.exit("[ERROR] 'h5py' not found. Install with: pip install h5py")

    try:
        import faiss
    except ImportError:
        sys.exit("[ERROR] 'faiss' not found. Install with: conda install -c pytorch faiss-cpu")

    input_dir = Path(args.input_dir)
    db_dir = Path(args.database)
    db_dir.mkdir(parents=True, exist_ok=True)

    index_path = db_dir / f"{args.dataset}.index"
    meta_path = db_dir / f"{args.dataset}.parquet"

    if index_path.is_file() and not args.resume:
        sys.exit(
            f"[ERROR] {index_path} already exists. Use --resume to append, or delete it first."
        )

    # ------------------------------------------------------------------ #
    # 1. Discover all genome folders across grouping sub-directories
    # ------------------------------------------------------------------ #
    group_dirs = sorted([
        d for d in input_dir.iterdir()
        if d.is_dir() and d.name.startswith(args.subdir_prefix)
    ])
    if not group_dirs:
        sys.exit(f"[ERROR] No sub-directories found in {input_dir} (prefix filter: '{args.subdir_prefix}').")

    genome_folders: list[tuple[Path, str]] = []
    for gdir in group_dirs:
        for genome_dir in sorted(gdir.iterdir()):
            if genome_dir.is_dir() and genome_dir.name.startswith(args.genome_prefix):
                genome_folders.append((genome_dir, genome_dir.name))

    n_genomes = len(genome_folders)
    print(f"[INFO] Found {len(group_dirs)} grouping dirs, {n_genomes:,} genome folders total.", flush=True)

    if n_genomes == 0:
        sys.exit(f"[ERROR] No genome directories found (prefix filter: '{args.genome_prefix}').")

    # ------------------------------------------------------------------ #
    # 2. Resume: load existing protein IDs to skip
    # ------------------------------------------------------------------ #
    existing_ids: set[tuple[str, str]] = set()   # (genome folder, protein_id)
    if args.resume and meta_path.is_file():
        print(f"[INFO] Resuming — loading existing protein IDs from {meta_path} …", flush=True)
        existing_df = pd.read_parquet(meta_path)
        folder_col = next((c for c in ("genome_folder", "ep_folder") if c in existing_df.columns), None)
        folders = existing_df[folder_col].astype(str) if folder_col else [""] * len(existing_df)
        existing_ids = set(zip(folders, existing_df["protein_id"].astype(str)))
        print(f"[INFO] {len(existing_ids):,} proteins already in dataset.", flush=True)
        del existing_df

    # ------------------------------------------------------------------ #
    # 3. Load or create FAISS index
    # ------------------------------------------------------------------ #
    DIM = 1024
    if args.resume and index_path.is_file():
        print(f"[INFO] Loading existing FAISS index from {index_path} …", flush=True)
        index = faiss.read_index(str(index_path))
        print(f"[INFO] Index loaded — {index.ntotal:,} vectors.", flush=True)
    else:
        print(f"[INFO] Creating new FAISS IndexFlatIP (dim={DIM}) …", flush=True)
        index = faiss.IndexFlatIP(DIM)

    # ------------------------------------------------------------------ #
    # 4. Process each genome folder
    # ------------------------------------------------------------------ #
    all_meta_rows: list[dict] = []
    vec_buffer: list[np.ndarray] = []
    buffer_size = 0
    n_added_total = 0
    n_skipped_total = 0
    n_missing_h5 = 0

    def _flush_buffer():
        nonlocal buffer_size
        if not vec_buffer:
            return
        vecs = np.vstack(vec_buffer).astype(np.float32)
        vecs = _normalize(vecs)
        index.add(vecs)
        vec_buffer.clear()
        buffer_size = 0

    for g_idx, (genome_dir, genome_id) in enumerate(genome_folders, start=1):
        prott5_dir = genome_dir / f"{genome_id}_prott5"
        h5_path = prott5_dir / f"{genome_id}_prott5_embeddings" / _H5_FILENAME

        if not h5_path.is_file():
            if g_idx <= 10 or g_idx % 100 == 0:
                print(f"  [{g_idx}/{n_genomes}] SKIP {genome_id} — no H5 at {h5_path}", flush=True)
            n_missing_h5 += 1
            continue

        go_map: dict[str, str] = {}
        if not args.skip_go and prott5_dir.is_dir():
            go_map = _read_go_files(prott5_dir, genome_id)

        n_added = 0
        n_skipped = 0
        with h5py.File(h5_path, "r") as h5f:
            for h5_key in h5f.keys():
                attrs = dict(h5f[h5_key].attrs)
                protein_id = str(attrs.get("original_id", h5_key))

                if (genome_id, protein_id) in existing_ids:
                    n_skipped += 1
                    continue

                vec = np.array(h5f[h5_key], dtype=np.float32)
                vec_buffer.append(vec)
                buffer_size += 1

                all_meta_rows.append({
                    "protein_id": protein_id,
                    "genome_folder": genome_id,
                    "go_terms": go_map.get(protein_id),
                    "dataset": args.dataset,
                })

                existing_ids.add((genome_id, protein_id))
                n_added += 1

                if buffer_size >= args.batch_size:
                    print(f"  [{g_idx}/{n_genomes}] Flushing {buffer_size:,} vectors to index …", flush=True)
                    _flush_buffer()

        n_added_total += n_added
        n_skipped_total += n_skipped

        if g_idx % 100 == 0 or g_idx == n_genomes:
            print(
                f"  [{g_idx}/{n_genomes}] {genome_id}: +{n_added:,} proteins "
                f"(total so far: {n_added_total:,}, index: {index.ntotal + buffer_size:,})",
                flush=True,
            )

    if vec_buffer:
        print(f"[INFO] Flushing final {buffer_size:,} vectors …", flush=True)
        _flush_buffer()

    print(f"\n[INFO] All genome folders processed.", flush=True)
    print(f"  Added:       {n_added_total:,} proteins", flush=True)
    print(f"  Skipped:     {n_skipped_total:,} duplicates", flush=True)
    print(f"  Missing H5:  {n_missing_h5:,} genome folders", flush=True)
    print(f"  FAISS total: {index.ntotal:,} vectors", flush=True)

    if n_added_total == 0:
        print("[INFO] Nothing new to add. Exiting without writing files.", flush=True)
        return

    # ------------------------------------------------------------------ #
    # 5. Write FAISS index
    # ------------------------------------------------------------------ #
    print(f"\n[INFO] Writing FAISS index to {index_path} …", flush=True)
    faiss.write_index(index, str(index_path))
    print(f"[INFO] Index written.", flush=True)

    # ------------------------------------------------------------------ #
    # 6. Write parquet metadata
    # ------------------------------------------------------------------ #
    print(f"[INFO] Writing metadata to {meta_path} …", flush=True)
    new_meta = pd.DataFrame(all_meta_rows)

    if args.resume and meta_path.is_file():
        existing_meta = pd.read_parquet(meta_path)
        meta = pd.concat([existing_meta, new_meta], ignore_index=True)
    else:
        meta = new_meta

    meta.to_parquet(meta_path, index=False)
    print(f"[INFO] Parquet written — {len(meta):,} rows, columns: {meta.columns.tolist()}.", flush=True)

    # ------------------------------------------------------------------ #
    # 7. Sanity check
    # ------------------------------------------------------------------ #
    if index.ntotal != len(meta):
        print(
            f"[ERROR] Mismatch: FAISS index has {index.ntotal:,} vectors but "
            f"parquet has {len(meta):,} rows. Database may be corrupted.",
            flush=True,
        )
        sys.exit(1)

    print(
        f"\n[batch_add_protist_dir] Done.\n"
        f"  Dataset '{args.dataset}': {index.ntotal:,} proteins\n"
        f"  Index:   {index_path}\n"
        f"  Parquet: {meta_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
