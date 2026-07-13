#!/usr/bin/env python3
"""
NEBULA — Nearest-neighbour EmBedding-based search in protein space for Ultra-LArge datasets

Usage
-----
  python nebula.py --query proteins.fasta --database database/ --top-k 10 --output results.tsv

Optional metadata filtering (pandas eval syntax):
  --filter "phylum == 'Chordata'"
  --filter "species in ['HUMAN', 'MOUSE']"

For GPU acceleration: --device cuda  (or cuda:0, cuda:1, …)
"""

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="nebula.py",
        description=(
            "NEBULA: protein embedding nearest-neighbour search.\n"
            "Embeds query sequences with ProtT5 and retrieves the top-k most similar\n"
            "proteins from the NEBULA reference database using FAISS."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    p.add_argument(
        "--query", "-q",
        required=True,
        metavar="FASTA",
        help="Input protein FASTA file (single or multi-FASTA).",
    )
    p.add_argument(
        "--database", "-d",
        required=True,
        metavar="DIR",
        help=(
            "Path to the NEBULA database directory. Must contain "
            "global_flat.index and global_flat.parquet."
        ),
    )
    p.add_argument(
        "--top-k", "-k",
        type=int,
        default=10,
        metavar="N",
        help="Number of nearest neighbours to retrieve per query (default: 10).",
    )
    p.add_argument(
        "--output", "-o",
        default="nebula_results.tsv",
        metavar="TSV",
        help="Output TSV file path (default: nebula_results.tsv).",
    )
    p.add_argument(
        "--filter", "-f",
        default=None,
        metavar="EXPR",
        dest="filter_expr",
        help=(
            "Optional metadata filter in pandas eval syntax. "
            "Example: \"phylum == 'Chordata'\" or \"species == 'HUMAN'\". "
            "Available columns depend on the database (see database/README.md)."
        ),
    )
    p.add_argument(
        "--device",
        default="cpu",
        metavar="DEVICE",
        help=(
            "PyTorch device for ProtT5 inference: 'cpu' (default) or "
            "'cuda' / 'cuda:0' for GPU. GPU strongly recommended for large inputs."
        ),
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
        "--search-batch-size",
        type=int,
        default=256,
        metavar="N",
        help="Number of query vectors per FAISS search batch (default: 256).",
    )
    p.add_argument(
        "--max-seq-length",
        type=int,
        default=0,
        metavar="N",
        help=(
            "Length threshold in amino acids for long-sequence handling (default: 0 = disabled). "
            "On a 12 GB GPU, sequences longer than ~3,000 aa may cause CUDA out-of-memory errors "
            "even with --embed-batch-size 1. Set to e.g. 3000 and combine with --long-seq-action "
            "to control what happens to sequences above this limit."
        ),
    )
    p.add_argument(
        "--long-seq-action",
        choices=["truncate", "skip"],
        default="truncate",
        help=(
            "What to do with sequences that exceed --max-seq-length (default: truncate). "
            "'truncate': keep the first N amino acids and embed the shortened sequence. "
            "The result reflects the N-terminal portion only — suitable when functional domains "
            "are likely within the first --max-seq-length residues. "
            "'skip': exclude the sequence entirely from embedding and results. "
            "Safer when you do not want partial embeddings in the output."
        ),
    )

    return p.parse_args()


def main() -> None:
    args = parse_args()

    # ------------------------------------------------------------------ #
    # 1. Parse input FASTA
    # ------------------------------------------------------------------ #
    from src.utils import parse_fasta, sequence_id

    print(f"\n[NEBULA] Reading query sequences from: {args.query}", flush=True)
    records = list(parse_fasta(args.query))
    if not records:
        sys.exit(f"[ERROR] No sequences found in {args.query}.")

    seq_ids = [sequence_id(hdr) for hdr, _ in records]
    sequences = [seq for _, seq in records]
    print(f"[INFO] {len(sequences)} sequence(s) to process.", flush=True)

    if args.max_seq_length > 0:
        long_mask = [len(s) > args.max_seq_length for s in sequences]
        n_long = sum(long_mask)
        if n_long:
            if args.long_seq_action == "truncate":
                print(
                    f"[INFO] {n_long} sequence(s) exceed {args.max_seq_length} aa and will be "
                    f"truncated to {args.max_seq_length} aa (--long-seq-action truncate). "
                    f"Embeddings will reflect only the N-terminal portion.",
                    flush=True,
                )
                sequences = [s[:args.max_seq_length] for s in sequences]
            else:  # skip
                print(
                    f"[INFO] {n_long} sequence(s) exceed {args.max_seq_length} aa and will be "
                    f"excluded from embedding and results (--long-seq-action skip).",
                    flush=True,
                )
                seq_ids  = [sid for sid, long in zip(seq_ids, long_mask) if not long]
                sequences = [s   for s,   long in zip(sequences, long_mask) if not long]
                print(f"[INFO] {len(sequences)} sequence(s) remaining.", flush=True)

    # ------------------------------------------------------------------ #
    # 2. Compute ProtT5 embeddings
    # ------------------------------------------------------------------ #
    print("\n[NEBULA] Step 1/2 — Generating ProtT5 embeddings …", flush=True)
    from src.embedder import load_model, embed_sequences

    tokenizer, model, device_obj = load_model(device=args.device)
    query_embeddings = embed_sequences(
        seq_ids=seq_ids,
        sequences=sequences,
        tokenizer=tokenizer,
        model=model,
        device=device_obj,
        batch_size=args.embed_batch_size,
    )

    # Free GPU memory before loading FAISS index
    del model, tokenizer
    try:
        import torch
        if device_obj.type == "cuda":
            torch.cuda.empty_cache()
    except Exception:
        pass

    # ------------------------------------------------------------------ #
    # 3. FAISS nearest-neighbour search
    # ------------------------------------------------------------------ #
    print("\n[NEBULA] Step 2/2 — Searching reference database …", flush=True)
    from src.searcher import search

    results_df = search(
        query_embeddings=query_embeddings,
        db_dir=args.database,
        top_k=args.top_k,
        batch_size=args.search_batch_size,
        filter_expr=args.filter_expr,
    )

    # ------------------------------------------------------------------ #
    # 4. Save results
    # ------------------------------------------------------------------ #
    out_path = Path(args.output)
    results_df.to_csv(out_path, sep="\t", index=False)
    print(f"\n[NEBULA] Done. Results written to: {out_path}", flush=True)
    print(f"         {len(results_df):,} hit(s) for {len(seq_ids)} quer{'y' if len(seq_ids) == 1 else 'ies'}.")


if __name__ == "__main__":
    main()
