#!/usr/bin/env python3
"""
batch_add_species_dir.py — Build a NEBULA dataset from a directory of per-species
HDF5 embedding files.

Expected input structure:
    input_dir/
    ├── Species_A/
    │   ├── reduced_embeddings_file.h5   ← ProtT5 embeddings (bio-embeddings format)
    │   └── *_GOs_merged.tsv            ← GO annotations (optional)
    ├── Species_B/
    │   └── ...
    └── ...

Each HDF5 file is expected to use the bio-embeddings format:
    - Key: MD5 hash string
    - Attribute 'original_id': real protein identifier

GO annotation files (tab-separated):
    protein_id<TAB>GO:XXXX, GO:YYYY, ...

Output (in --database directory):
    {dataset}.index    ← FAISS flat inner-product index (float32, L2-normalised)
    {dataset}.parquet  ← metadata: protein_id, species_folder, go_terms, dataset

Metadata can be enriched later with phylum, taxonomy, etc. by joining on protein_id.

Repeated protein IDs: a protein is skipped only if the same protein ID was already added for the SAME species
folder (a duplicate within one species). The same ID in different species is kept, because identical conserved
sequences occur in several species and each species is a separate proteome.

Usage
-----
python batch_add_species_dir.py \\
    --input-dir /path/to/viridiplantae_species \\
    --database  /path/to/NEBULA/database \\
    --dataset   viridiplantae

python batch_add_species_dir.py \\
    --input-dir /path/to/non_viridi_species \\
    --database  /path/to/NEBULA/database \\
    --dataset   non_viridi
"""

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_EPS = 1e-12
_H5_FILENAME = "reduced_embeddings_file.h5"
_GO_GLOB = "*_GOs_merged.tsv"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="batch_add_species_dir.py",
        description=(
            "Build a NEBULA dataset (*.index + *.parquet) from a directory of\n"
            "per-species HDF5 embedding files (bio-embeddings format)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--input-dir", "-i", required=True, metavar="DIR",
        help="Directory containing one sub-folder per species, each with reduced_embeddings_file.h5.",
    )
    p.add_argument(
        "--database", "-d", required=True, metavar="DIR",
        help="NEBULA database directory. Output files are written here as {dataset}.index and {dataset}.parquet.",
    )
    p.add_argument(
        "--dataset", required=True, metavar="NAME",
        help="Dataset label (e.g. 'viridiplantae'). Used as the output filename stem and stored in the parquet.",
    )
    p.add_argument(
        "--batch-size", type=int, default=500_000, metavar="N",
        help="Number of vectors added to the FAISS index in one go (default: 500000).",
    )
    p.add_argument(
        "--skip-go", action="store_true",
        help="Skip loading GO annotation files even if present.",
    )
    p.add_argument(
        "--resume", action="store_true",
        help=(
            "If {dataset}.parquet already exists, skip species whose protein IDs are already present. "
            "Useful for resuming an interrupted run. "
            "WARNING: appending to an existing index requires reloading it (memory-intensive)."
        ),
    )
    return p.parse_args()


def _normalize(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, _EPS)


def _read_go_file(go_path: Path) -> dict[str, str]:
    """Read *_GOs_merged.tsv → {protein_id: 'GO:XXXX, GO:YYYY, ...'}."""
    go_map: dict[str, str] = {}
    with open(go_path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t", 1)
            if len(parts) == 2:
                go_map[parts[0]] = parts[1].strip()
    return go_map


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
    # 1. Discover species folders
    # ------------------------------------------------------------------ #
    species_dirs = sorted([d for d in input_dir.iterdir() if d.is_dir()])
    n_species = len(species_dirs)
    print(f"[INFO] Found {n_species:,} species folders in {input_dir}.", flush=True)

    if n_species == 0:
        sys.exit(f"[ERROR] No sub-directories found in {input_dir}.")

    # ------------------------------------------------------------------ #
    # 2. Resume: load existing IDs to skip
    # ------------------------------------------------------------------ #
    existing_ids: set[tuple[str, str]] = set()   # (species/genome folder, protein_id)
    if args.resume and meta_path.is_file():
        print(f"[INFO] Resuming — loading existing protein IDs from {meta_path} …", flush=True)
        existing_df = pd.read_parquet(meta_path)
        folder_col = next((c for c in ("species_folder", "genome_folder", "ep_folder") if c in existing_df.columns), None)
        folders = existing_df[folder_col].astype(str) if folder_col else [""] * len(existing_df)
        existing_ids = set(zip(folders, existing_df["protein_id"].astype(str)))
        print(f"[INFO] {len(existing_ids):,} proteins already in dataset.", flush=True)
        del existing_df

    # ------------------------------------------------------------------ #
    # 3. Load or create the FAISS index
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
    # 4. Process each species folder
    # ------------------------------------------------------------------ #
    all_meta_rows: list[dict] = []
    vec_buffer: list[np.ndarray] = []
    buffer_size = 0
    n_added_total = 0
    n_skipped_total = 0

    def _flush_buffer():
        nonlocal buffer_size
        if not vec_buffer:
            return
        vecs = np.vstack(vec_buffer).astype(np.float32)
        vecs = _normalize(vecs)
        index.add(vecs)
        vec_buffer.clear()
        buffer_size = 0

    for sp_idx, sp_dir in enumerate(species_dirs, start=1):
        h5_path = sp_dir / _H5_FILENAME
        if not h5_path.is_file():
            print(f"  [{sp_idx}/{n_species}] SKIP {sp_dir.name} — no {_H5_FILENAME}", flush=True)
            continue

        # Load GO annotations for this species (optional)
        go_map: dict[str, str] = {}
        if not args.skip_go:
            go_files = list(sp_dir.glob(_GO_GLOB))
            if go_files:
                go_map = _read_go_file(go_files[0])

        # Read H5
        n_added = 0
        n_skipped = 0
        with h5py.File(h5_path, "r") as h5f:
            for h5_key in h5f.keys():
                attrs = dict(h5f[h5_key].attrs)
                protein_id = str(attrs.get("original_id", h5_key))

                if (sp_dir.name, protein_id) in existing_ids:
                    n_skipped += 1
                    continue

                vec = np.array(h5f[h5_key], dtype=np.float32)
                vec_buffer.append(vec)
                buffer_size += 1

                all_meta_rows.append({
                    "protein_id": protein_id,
                    "species_folder": sp_dir.name,
                    "go_terms": go_map.get(protein_id),
                    "dataset": args.dataset,
                })

                existing_ids.add((sp_dir.name, protein_id))
                n_added += 1

                if buffer_size >= args.batch_size:
                    _flush_buffer()

        n_added_total += n_added
        n_skipped_total += n_skipped

        if sp_idx % 50 == 0 or sp_idx == n_species:
            print(
                f"  [{sp_idx}/{n_species}] {sp_dir.name}: +{n_added:,} proteins "
                f"(total so far: {n_added_total:,})",
                flush=True,
            )

    # Flush any remaining vectors
    _flush_buffer()

    print(f"\n[INFO] All species processed.", flush=True)
    print(f"  Added:   {n_added_total:,} proteins", flush=True)
    print(f"  Skipped: {n_skipped_total:,} duplicates", flush=True)
    print(f"  FAISS index total: {index.ntotal:,} vectors", flush=True)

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
        f"\n[batch_add_species_dir] Done.\n"
        f"  Dataset '{args.dataset}': {index.ntotal:,} proteins\n"
        f"  Index:   {index_path}\n"
        f"  Parquet: {meta_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
