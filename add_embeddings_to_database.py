#!/usr/bin/env python3
"""
add_embeddings_to_database.py — Append pre-computed embeddings (HDF5) to the NEBULA database.

Use this script when you already have ProtT5 embeddings stored in an HDF5 file
and want to add them to the NEBULA reference database without re-computing them.

For adding new sequences that have NOT been embedded yet, use add_seqs_to_database.py instead.

Two HDF5 formats are supported
-------------------------------
1. bio-embeddings / FANTASIA format:
   Each dataset has an 'original_id' attribute containing the real protein identifier.
   The key itself is a hash and is ignored.
   Example key:  "parte1|00005843e88e0893bd94af9d22cbaa58"
   Attribute:    original_id = "GPI7_YEAST"

2. Simple format (e.g. output saved from NEBULA's own embedder or HuggingFace):
   The key is directly the protein identifier. No special attributes needed.
   Example key:  "GPI7_YEAST"   or   "sp|P12345|GENE_HUMAN"

The script detects the format automatically: if an 'original_id' attribute is present
it is used; otherwise the key itself (stripping any 'prefix|' part) is used as the ID.

Species extraction
------------------
The species code is parsed automatically from the protein ID by taking the
part after the last underscore (e.g. 'GPI7_YEAST' → species='YEAST').
This can be overridden with --species if all proteins share the same species,
or left empty if species information is not available.

Usage examples
--------------
# Add GOA UniProt embeddings (bio-embeddings format) with GO annotations
python add_embeddings_to_database.py \\
    --h5 lookup_table_GOA_2025/concatenated_embeddings_unique_keys.h5 \\
    --database database/ \\
    --dataset GOA_uniprot_2025 \\
    --annotations lookup_table_GOA_2025/annotations_2025_HQ.txt \\
    --backup

# Add embeddings in simple format (key = protein_id)
python add_embeddings_to_database.py \\
    --h5 my_embeddings.h5 \\
    --database database/ \\
    --dataset my_dataset \\
    --phylum Chordata \\
    --backup

# With an additional metadata TSV for extra columns (phylum, taxonomy, etc.)
python add_embeddings_to_database.py \\
    --h5 embeddings.h5 \\
    --database database/ \\
    --dataset GOA_uniprot_2025 \\
    --annotations annotations.txt \\
    --metadata extra_metadata.tsv \\
    --backup
"""

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

_EPS = 1e-12


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="add_embeddings_to_database.py",
        description=(
            "Append pre-computed ProtT5 embeddings from an HDF5 file to the NEBULA database.\n"
            "Supports both bio-embeddings/FANTASIA format (original_id attribute) and\n"
            "simple format (protein ID as key). Vectors are L2-normalised before indexing."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--h5", required=True, metavar="FILE",
        help=(
            "HDF5 file with pre-computed embeddings. "
            "Supports bio-embeddings format (original_id attribute) and simple format (key = protein_id)."
        ),
    )
    p.add_argument(
        "--database", "-d", required=True, metavar="DIR",
        help="NEBULA database directory. Embeddings are written to {dataset}.index and {dataset}.parquet.",
    )
    p.add_argument(
        "--dataset", required=True, metavar="NAME",
        help=(
            "Label for this set of proteins (e.g. 'GOA_uniprot_2025'). "
            "Stored in the 'dataset' metadata column and available for --filter in nebula.py."
        ),
    )
    p.add_argument(
        "--annotations", default=None, metavar="FILE",
        help=(
            "GO annotation file (tab-separated: protein_id <TAB> GO:XXXXXX,GO:YYYYYY). "
            "When provided, GO terms are stored in a 'go_terms' column in the metadata."
        ),
    )
    p.add_argument(
        "--metadata", "-m", default=None, metavar="FILE",
        help=(
            "Optional CSV or TSV with additional metadata columns. "
            "Must contain a 'protein_id' column matching the protein identifiers in the H5 file."
        ),
    )
    p.add_argument(
        "--phylum", default=None, metavar="NAME",
        help="Taxonomic phylum to assign to all proteins (e.g. 'Opisthokonta'). Optional.",
    )
    p.add_argument(
        "--species", default=None, metavar="CODE",
        help=(
            "Override species code for all proteins. "
            "By default, species is parsed from the protein ID (part after last underscore, "
            "e.g. 'GPI7_YEAST' → 'YEAST'). Use this if the ID format does not follow that convention."
        ),
    )
    p.add_argument(
        "--backup", action="store_true",
        help="Create timestamped backups of the index and parquet before modifying. Strongly recommended.",
    )
    p.add_argument(
        "--skip-duplicates", action="store_true", default=True,
        help="Skip proteins whose ID already exists in the database (default: True).",
    )
    p.add_argument(
        "--no-skip-duplicates", action="store_false", dest="skip_duplicates",
        help="Add proteins even if their ID already exists in the database.",
    )
    p.add_argument(
        "--batch-size", type=int, default=100000, metavar="N",
        help="Number of vectors to add to the FAISS index at once (default: 100000).",
    )
    return p.parse_args()


def _get_dataset_paths(db_dir: Path, dataset: str) -> tuple[Path, Path]:
    """Return paths for the dataset-specific index and parquet files."""
    index_path = db_dir / f"{dataset}.index"
    meta_path = db_dir / f"{dataset}.parquet"
    return index_path, meta_path


def _backup(index_path: Path, meta_path: Path) -> None:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    for path in (index_path, meta_path):
        backup_path = path.with_suffix(f".{ts}{path.suffix}")
        shutil.copy2(path, backup_path)
        print(f"[INFO] Backup saved: {backup_path}", flush=True)


def _normalize(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, _EPS)


def _parse_species(protein_id: str) -> str:
    """Extract species code from protein ID (part after last underscore)."""
    return protein_id.rsplit("_", 1)[-1] if "_" in protein_id else ""


def _resolve_protein_id(h5_key: str, attrs: dict) -> str:
    """
    Determine the real protein ID from an HDF5 entry.

    bio-embeddings format: reads 'original_id' attribute.
    Simple format: strips any 'prefix|' from the key and uses the remainder.
    """
    if "original_id" in attrs:
        return str(attrs["original_id"])
    # Simple format: strip optional 'prefix|' batch label
    return h5_key.split("|", 1)[-1]


def _read_annotations(anno_path: Path) -> dict[str, str]:
    """
    Read GO annotation file (tab-separated: protein_id <TAB> GO:XXXX,GO:YYYY).
    Returns dict: protein_id → comma-separated GO terms string.
    """
    annotations = {}
    with open(anno_path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) >= 2:
                annotations[parts[0]] = parts[1]
    return annotations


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

    db_dir = Path(args.database)
    db_dir.mkdir(parents=True, exist_ok=True)
    index_path, meta_path = _get_dataset_paths(db_dir, args.dataset)

    # ------------------------------------------------------------------ #
    # 1. Load existing dataset metadata (or start empty for a new dataset)
    # ------------------------------------------------------------------ #
    if meta_path.is_file():
        print(f"[INFO] Loading existing metadata from {meta_path} …", flush=True)
        existing_meta = pd.read_parquet(meta_path)
        existing_meta["protein_id"] = existing_meta["protein_id"].astype(str)
        print(f"[INFO] Dataset '{args.dataset}' currently contains {len(existing_meta):,} proteins.", flush=True)
    else:
        print(f"[INFO] No existing dataset file found — creating new dataset '{args.dataset}'.", flush=True)
        existing_meta = pd.DataFrame(columns=["protein_id"])

    existing_ids = set(existing_meta["protein_id"])

    # ------------------------------------------------------------------ #
    # 2. Read H5 file — resolve protein IDs, detect format, deduplicate
    # ------------------------------------------------------------------ #
    print(f"\n[INFO] Reading HDF5 file: {args.h5} …", flush=True)
    h5_path = Path(args.h5)
    if not h5_path.is_file():
        sys.exit(f"[ERROR] HDF5 file not found: {h5_path}")

    id_to_key: dict[str, str] = {}  # protein_id → h5_key (first occurrence wins)
    n_bio_format = 0
    n_simple_format = 0

    with h5py.File(h5_path, "r") as h5f:
        for h5_key in h5f.keys():
            attrs = dict(h5f[h5_key].attrs)
            protein_id = _resolve_protein_id(h5_key, attrs)
            if "original_id" in attrs:
                n_bio_format += 1
            else:
                n_simple_format += 1
            if protein_id not in id_to_key:
                id_to_key[protein_id] = h5_key

    if n_bio_format > 0 and n_simple_format == 0:
        print(f"[INFO] Detected format: bio-embeddings (original_id attribute).", flush=True)
    elif n_simple_format > 0 and n_bio_format == 0:
        print(f"[INFO] Detected format: simple (key = protein_id).", flush=True)
    else:
        print(
            f"[INFO] Mixed format detected: {n_bio_format:,} bio-embeddings entries, "
            f"{n_simple_format:,} simple entries.",
            flush=True,
        )

    n_duplicates_in_h5 = (n_bio_format + n_simple_format) - len(id_to_key)
    if n_duplicates_in_h5 > 0:
        print(
            f"[INFO] {n_duplicates_in_h5:,} duplicate protein IDs in H5 removed (kept first occurrence).",
            flush=True,
        )

    print(f"[INFO] {len(id_to_key):,} unique proteins found in HDF5.", flush=True)

    # Filter proteins already in the database
    if args.skip_duplicates:
        duplicates = [pid for pid in id_to_key if pid in existing_ids]
        if duplicates:
            print(
                f"[WARNING] {len(duplicates):,} protein(s) already exist in the database and will be skipped.\n"
                f"  Examples: {duplicates[:5]}",
                flush=True,
            )
            id_to_key = {pid: key for pid, key in id_to_key.items() if pid not in existing_ids}

    if not id_to_key:
        sys.exit("[INFO] No new proteins to add after filtering duplicates. Exiting.")

    new_protein_ids = list(id_to_key.keys())
    new_h5_keys = [id_to_key[pid] for pid in new_protein_ids]
    print(f"[INFO] {len(new_protein_ids):,} new proteins will be added.", flush=True)

    # ------------------------------------------------------------------ #
    # 3. Load GO annotations (optional)
    # ------------------------------------------------------------------ #
    annotations: dict[str, str] = {}
    if args.annotations:
        anno_path = Path(args.annotations)
        if not anno_path.is_file():
            sys.exit(f"[ERROR] Annotations file not found: {anno_path}")
        print(f"[INFO] Reading GO annotations from {anno_path} …", flush=True)
        annotations = _read_annotations(anno_path)
        matched = sum(1 for pid in new_protein_ids if pid in annotations)
        print(
            f"[INFO] GO annotations found for {matched:,} / {len(new_protein_ids):,} new proteins.",
            flush=True,
        )

    # ------------------------------------------------------------------ #
    # 4. Load optional extra metadata file
    # ------------------------------------------------------------------ #
    meta_lookup = None
    if args.metadata:
        meta_file = Path(args.metadata)
        if not meta_file.is_file():
            sys.exit(f"[ERROR] Metadata file not found: {meta_file}")
        sep = "\t" if meta_file.suffix.lower() in (".tsv", ".txt") else ","
        meta_file_df = pd.read_csv(meta_file, sep=sep)
        if "protein_id" not in meta_file_df.columns:
            sys.exit(
                f"[ERROR] Metadata file must have a 'protein_id' column.\n"
                f"  Found: {meta_file_df.columns.tolist()}"
            )
        meta_file_df["protein_id"] = meta_file_df["protein_id"].astype(str)
        meta_lookup = meta_file_df.set_index("protein_id")
        print(
            f"[INFO] Extra metadata file: {len(meta_file_df):,} rows, "
            f"columns: {meta_file_df.columns.tolist()}",
            flush=True,
        )

    # ------------------------------------------------------------------ #
    # 5. Build new metadata rows
    # ------------------------------------------------------------------ #
    print(f"\n[INFO] Building metadata rows …", flush=True)
    rows = []
    for pid in new_protein_ids:
        row: dict = {
            "protein_id": pid,
            "species": args.species if args.species else _parse_species(pid),
            "phylum": args.phylum,
            "dataset": args.dataset,
        }
        if annotations:
            row["go_terms"] = annotations.get(pid, None)
        if meta_lookup is not None and pid in meta_lookup.index:
            for col, val in meta_lookup.loc[pid].items():
                if col not in row:
                    row[col] = val
        rows.append(row)

    new_meta = pd.DataFrame(rows)

    # ------------------------------------------------------------------ #
    # 6. Backup (optional)
    # ------------------------------------------------------------------ #
    if args.backup:
        print(f"\n[INFO] Creating backups …", flush=True)
        _backup(index_path, meta_path)

    # ------------------------------------------------------------------ #
    # 7. Load embeddings from H5 in batches, normalise, add to FAISS index
    # ------------------------------------------------------------------ #
    if index_path.is_file():
        print(f"\n[INFO] Loading FAISS index from {index_path} …", flush=True)
        index = faiss.read_index(str(index_path))
        n_before = index.ntotal
        print(f"[INFO] Index loaded — {n_before:,} vectors.", flush=True)
    else:
        print(f"\n[INFO] Creating new FAISS index for dataset '{args.dataset}' …", flush=True)
        # Detect embedding dimension from the first H5 entry
        with h5py.File(h5_path, "r") as h5f:
            first_key = next(iter(h5f.keys()))
            dim = np.array(h5f[first_key], dtype=np.float32).shape[-1]
        index = faiss.IndexFlatIP(dim)
        n_before = 0
        print(f"[INFO] New index created (dim={dim}).", flush=True)

    n_new = len(new_h5_keys)
    n_added = 0

    with h5py.File(h5_path, "r") as h5f:
        for start in range(0, n_new, args.batch_size):
            end = min(start + args.batch_size, n_new)
            batch_keys = new_h5_keys[start:end]

            print(
                f"[INFO] Processing embeddings {start + 1}–{end} / {n_new} …",
                flush=True,
            )

            vecs = np.stack(
                [np.array(h5f[k], dtype=np.float32) for k in batch_keys], axis=0
            )
            vecs = _normalize(vecs)
            index.add(vecs)
            n_added += len(batch_keys)

    print(f"[INFO] Saving updated FAISS index …", flush=True)
    faiss.write_index(index, str(index_path))
    print(
        f"[INFO] FAISS index updated: {n_before:,} → {index.ntotal:,} vectors.",
        flush=True,
    )

    # ------------------------------------------------------------------ #
    # 8. Update parquet metadata
    # ------------------------------------------------------------------ #
    print(f"[INFO] Saving updated metadata …", flush=True)
    updated_meta = pd.concat([existing_meta, new_meta], ignore_index=True)
    updated_meta.to_parquet(meta_path, index=False)
    print(
        f"[INFO] Metadata updated: {len(existing_meta):,} → {len(updated_meta):,} rows.",
        flush=True,
    )

    # ------------------------------------------------------------------ #
    # 9. Sanity check
    # ------------------------------------------------------------------ #
    if index.ntotal != len(updated_meta):
        print(
            f"[ERROR] Mismatch: FAISS index has {index.ntotal:,} vectors but "
            f"parquet has {len(updated_meta):,} rows. Restore from backup if available.",
            flush=True,
        )
        sys.exit(1)

    print(
        f"\n[add_embeddings_to_database] Done. {n_added:,} protein(s) added.\n"
        f"  Total proteins in database: {index.ntotal:,}",
        flush=True,
    )


if __name__ == "__main__":
    main()
