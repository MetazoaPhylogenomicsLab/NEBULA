#!/usr/bin/env python3
"""
add_seqs_to_database.py — Expand the NEBULA reference database with new protein sequences.

This script embeds new protein sequences with ProtT5 and appends them to the
existing FAISS index and parquet metadata table.

Two ways to supply metadata for the new proteins:

  1. A metadata file (--metadata):
     A CSV or TSV file with at least a 'protein_id' column matching the FASTA
     sequence IDs, plus any additional columns (phylum, species, etc.).
     Use this when proteins come from multiple species or have varying metadata.

  2. Per-run flags (--phylum / --species):
     A phylum and/or species value applied uniformly to all sequences in the
     FASTA. Use this when adding proteins from a single genome.

The two approaches can be combined: the metadata file takes priority for any
protein_id present in it; flags fill in values for the remaining sequences.

Usage examples
--------------
# All proteins from one genome (flags only):
python add_seqs_to_database.py \\
    --fasta new_genome.fasta \\
    --database database/ \\
    --dataset my_dataset \\
    --phylum Chordata \\
    --species HUMAN

# Mixed sources (metadata file):
python add_seqs_to_database.py \\
    --fasta new_proteins.fasta \\
    --database database/ \\
    --dataset my_dataset \\
    --metadata new_proteins_meta.tsv

# With backup and GPU:
python add_seqs_to_database.py \\
    --fasta new_genome.fasta \\
    --database database/ \\
    --dataset my_new_genome \\
    --phylum Arthropoda --species DROME \\
    --device cuda \\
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
        prog="add_seqs_to_database.py",
        description=(
            "Add new protein sequences to the NEBULA reference database.\n"
            "Computes ProtT5 embeddings and appends them to the FAISS index\n"
            "and parquet metadata table."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    p.add_argument(
        "--fasta", "-f",
        required=True,
        metavar="FASTA",
        help="Input protein FASTA file with new sequences to add (single or multi-FASTA).",
    )
    p.add_argument(
        "--database", "-d",
        required=True,
        metavar="DIR",
        help="Path to the NEBULA database directory. Sequences are written to {dataset}.index and {dataset}.parquet.",
    )
    p.add_argument(
        "--dataset",
        required=True,
        metavar="NAME",
        help=(
            "Label for this set of proteins (e.g. 'metazoa_prot'). "
            "Stored in the 'dataset' metadata column and available for --filter in nebula.py. "
            "A new index + parquet pair is created if this dataset does not yet exist."
        ),
    )

    meta = p.add_argument_group("metadata (at least one of --metadata or --phylum/--species is recommended)")
    meta.add_argument(
        "--metadata", "-m",
        default=None,
        metavar="FILE",
        help=(
            "CSV or TSV file with metadata for the new proteins. "
            "Must contain a 'protein_id' column matching FASTA sequence IDs. "
            "Any additional columns (phylum, species, …) will be added to the database."
        ),
    )
    meta.add_argument(
        "--phylum",
        default=None,
        metavar="NAME",
        help="Taxonomic phylum to assign to all sequences (e.g. 'Chordata'). Used when no --metadata is provided or as a fallback.",
    )
    meta.add_argument(
        "--species",
        default=None,
        metavar="CODE",
        help="Species code to assign to all sequences (e.g. 'HUMAN'). Used when no --metadata is provided or as a fallback.",
    )

    p.add_argument(
        "--device",
        default="cpu",
        metavar="DEVICE",
        help="PyTorch device for ProtT5 inference: 'cpu' (default) or 'cuda' / 'cuda:0'. GPU recommended for large inputs.",
    )
    p.add_argument(
        "--embed-batch-size",
        type=int,
        default=4,
        metavar="N",
        help=(
            "Number of sequences per embedding batch (default: 4). "
            "Reduce to 1 if you get CUDA out-of-memory errors with very long sequences (>2,000 aa). "
            "Increase to 8–16 if you have a GPU with >24 GB VRAM and short sequences."
        ),
    )
    p.add_argument(
        "--max-seq-length",
        type=int,
        default=0,
        metavar="N",
        help=(
            "Length threshold in amino acids for long-sequence handling (default: 0 = disabled). "
            "On a 12 GB GPU, sequences longer than ~5,000 aa cause CUDA out-of-memory errors "
            "even with --embed-batch-size 1. Combine with --long-seq-action to control behaviour."
        ),
    )
    p.add_argument(
        "--long-seq-action",
        choices=["truncate", "skip"],
        default="truncate",
        help=(
            "What to do with sequences that exceed --max-seq-length (default: truncate). "
            "'truncate': keep the first N amino acids and embed the shortened sequence. "
            "'skip': exclude the sequence entirely — it will not be added to the database."
        ),
    )
    p.add_argument(
        "--backup",
        action="store_true",
        help=(
            "Create timestamped backups of the dataset index and parquet "
            "before modifying them. Strongly recommended for large datasets."
        ),
    )
    p.add_argument(
        "--skip-duplicates",
        action="store_true",
        default=True,
        help="Skip sequences whose protein_id already exists in the database (default: True).",
    )
    p.add_argument(
        "--no-skip-duplicates",
        action="store_false",
        dest="skip_duplicates",
        help="Add sequences even if their protein_id already exists in the database.",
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


def _load_metadata_file(meta_file: Path) -> pd.DataFrame:
    suffix = meta_file.suffix.lower()
    sep = "\t" if suffix in (".tsv", ".txt") else ","
    df = pd.read_csv(meta_file, sep=sep)
    if "protein_id" not in df.columns:
        sys.exit(
            f"[ERROR] Metadata file '{meta_file}' must contain a 'protein_id' column.\n"
            f"  Found columns: {df.columns.tolist()}"
        )
    df["protein_id"] = df["protein_id"].astype(str)
    return df


def _build_new_metadata(
    seq_ids: list[str],
    dataset: str,
    meta_file_df: pd.DataFrame | None,
    phylum: str | None,
    species: str | None,
) -> pd.DataFrame:
    """
    Build a metadata DataFrame for the new sequences.

    Priority: metadata file > flags > None.
    """
    rows = []
    meta_lookup = (
        meta_file_df.set_index("protein_id") if meta_file_df is not None else None
    )

    for sid in seq_ids:
        row: dict = {"protein_id": sid, "dataset": dataset}

        if meta_lookup is not None and sid in meta_lookup.index:
            file_row = meta_lookup.loc[sid]
            for col in file_row.index:
                row[col] = file_row[col]
        # Fill phylum/species from flags if not already set from metadata file
        if "phylum" not in row:
            row["phylum"] = phylum
        if "species" not in row:
            row["species"] = species

        rows.append(row)

    return pd.DataFrame(rows)


def _normalize(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, _EPS)


def main() -> None:
    args = parse_args()

    db_dir = Path(args.database)
    db_dir.mkdir(parents=True, exist_ok=True)
    index_path, meta_path = _get_dataset_paths(db_dir, args.dataset)

    # ------------------------------------------------------------------ #
    # 1. Parse input FASTA
    # ------------------------------------------------------------------ #
    from src.utils import parse_fasta, sequence_id

    print(f"\n[add_seqs_to_database] Reading sequences from: {args.fasta}", flush=True)
    records = list(parse_fasta(args.fasta))
    if not records:
        sys.exit(f"[ERROR] No sequences found in {args.fasta}.")

    all_ids = [sequence_id(hdr) for hdr, _ in records]
    all_seqs = [seq for _, seq in records]
    print(f"[INFO] {len(all_ids)} sequence(s) found in FASTA.", flush=True)

    if args.max_seq_length > 0:
        long_mask = [len(s) > args.max_seq_length for s in all_seqs]
        n_long = sum(long_mask)
        if n_long:
            if args.long_seq_action == "truncate":
                print(
                    f"[INFO] {n_long} sequence(s) exceed {args.max_seq_length} aa and will be "
                    f"truncated to {args.max_seq_length} aa (--long-seq-action truncate). "
                    f"Embeddings will reflect only the N-terminal portion.",
                    flush=True,
                )
                all_seqs = [s[:args.max_seq_length] for s in all_seqs]
            else:  # skip
                print(
                    f"[INFO] {n_long} sequence(s) exceed {args.max_seq_length} aa and will be "
                    f"excluded from embedding and database (--long-seq-action skip).",
                    flush=True,
                )
                all_ids  = [sid for sid, long in zip(all_ids, long_mask) if not long]
                all_seqs = [s   for s,   long in zip(all_seqs, long_mask) if not long]
                print(f"[INFO] {len(all_ids)} sequence(s) remaining.", flush=True)

    # ------------------------------------------------------------------ #
    # 2. Load existing dataset metadata (or start empty for a new dataset)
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
    # 3. Check for duplicates
    # ------------------------------------------------------------------ #
    duplicates = [sid for sid in all_ids if sid in existing_ids]
    if duplicates:
        if args.skip_duplicates:
            print(
                f"[WARNING] {len(duplicates)} sequence(s) already exist in the database "
                f"and will be skipped:\n  " + "\n  ".join(duplicates[:10])
                + ("\n  …" if len(duplicates) > 10 else ""),
                flush=True,
            )
            keep = [(sid, seq) for sid, seq in zip(all_ids, all_seqs) if sid not in existing_ids]
            if not keep:
                sys.exit("[INFO] No new sequences to add. Exiting.")
            seq_ids, sequences = zip(*keep)
            seq_ids, sequences = list(seq_ids), list(sequences)
        else:
            print(
                f"[WARNING] {len(duplicates)} sequence(s) already exist in the database. "
                "Adding anyway (--no-skip-duplicates).",
                flush=True,
            )
            seq_ids, sequences = all_ids, all_seqs
    else:
        seq_ids, sequences = all_ids, all_seqs

    print(f"[INFO] {len(seq_ids)} new sequence(s) will be added.", flush=True)

    # ------------------------------------------------------------------ #
    # 4. Load and validate metadata file (if provided)
    # ------------------------------------------------------------------ #
    meta_file_df = None
    if args.metadata:
        meta_file = Path(args.metadata)
        if not meta_file.is_file():
            sys.exit(f"[ERROR] Metadata file not found: {meta_file}")
        meta_file_df = _load_metadata_file(meta_file)
        print(
            f"[INFO] Metadata file loaded: {len(meta_file_df)} rows, "
            f"columns: {meta_file_df.columns.tolist()}",
            flush=True,
        )
        # Warn about sequences with no metadata entry
        no_meta = [sid for sid in seq_ids if sid not in set(meta_file_df["protein_id"])]
        if no_meta:
            print(
                f"[WARNING] {len(no_meta)} sequence(s) have no entry in the metadata file. "
                "They will use --phylum/--species flags or null values:\n  "
                + "\n  ".join(no_meta[:10])
                + ("\n  …" if len(no_meta) > 10 else ""),
                flush=True,
            )

    if args.metadata is None and args.phylum is None and args.species is None:
        print(
            "[WARNING] No metadata provided (no --metadata file and no --phylum/--species flags).\n"
            "  Proteins will be added with null metadata values.\n"
            "  Use --phylum and --species to annotate them.",
            flush=True,
        )

    # ------------------------------------------------------------------ #
    # 5. Compute ProtT5 embeddings
    # ------------------------------------------------------------------ #
    print(f"\n[add_seqs_to_database] Step 1/3 — Generating ProtT5 embeddings …", flush=True)
    from src.embedder import load_model, embed_sequences

    tokenizer, model, device_obj = load_model(device=args.device)
    new_embeddings = embed_sequences(
        seq_ids=seq_ids,
        sequences=sequences,
        tokenizer=tokenizer,
        model=model,
        device=device_obj,
        batch_size=args.embed_batch_size,
    )

    del model, tokenizer
    try:
        import torch
        if device_obj.type == "cuda":
            torch.cuda.empty_cache()
    except Exception:
        pass

    # Stack and L2-normalise
    new_vecs = np.stack([new_embeddings[sid] for sid in seq_ids], axis=0)
    new_vecs = _normalize(new_vecs)

    # ------------------------------------------------------------------ #
    # 6. Build new metadata rows
    # ------------------------------------------------------------------ #
    print(f"\n[add_seqs_to_database] Step 2/3 — Building metadata rows …", flush=True)
    new_meta = _build_new_metadata(
        seq_ids=seq_ids,
        dataset=args.dataset,
        meta_file_df=meta_file_df,
        phylum=args.phylum,
        species=args.species,
    )

    # ------------------------------------------------------------------ #
    # 7. Backup (optional)
    # ------------------------------------------------------------------ #
    if args.backup:
        print(f"\n[add_seqs_to_database] Creating backups …", flush=True)
        _backup(index_path, meta_path)

    # ------------------------------------------------------------------ #
    # 8. Append to FAISS index and parquet
    # ------------------------------------------------------------------ #
    print(f"\n[add_seqs_to_database] Step 3/3 — Updating database …", flush=True)

    try:
        import faiss
    except ImportError:
        sys.exit(
            "[ERROR] 'faiss' package not found.\n"
            "  Install with: conda install -c pytorch faiss-cpu"
        )

    # Load index (or create new one for a new dataset)
    if index_path.is_file():
        print(f"[INFO] Loading FAISS index ({index_path}) …", flush=True)
        index = faiss.read_index(str(index_path))
        n_before = index.ntotal
    else:
        dim = new_vecs.shape[1]
        print(f"[INFO] Creating new FAISS index for dataset '{args.dataset}' (dim={dim}) …", flush=True)
        index = faiss.IndexFlatIP(dim)
        n_before = 0

    index.add(new_vecs)
    faiss.write_index(index, str(index_path))
    print(f"[INFO] FAISS index updated: {n_before:,} → {index.ntotal:,} vectors.", flush=True)

    # Append metadata rows and save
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
            f"[ERROR] Mismatch after update: FAISS index has {index.ntotal:,} vectors "
            f"but parquet has {len(updated_meta):,} rows.\n"
            "  The database may be corrupted. Restore from backup if available.",
            flush=True,
        )
        sys.exit(1)

    print(
        f"\n[add_seqs_to_database] Done. {len(seq_ids)} protein(s) added to the database.\n"
        f"  Total proteins in database: {index.ntotal:,}",
        flush=True,
    )


if __name__ == "__main__":
    main()
