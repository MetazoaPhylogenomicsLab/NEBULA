#!/usr/bin/env python3
"""
NEBULA — Nearest-neighbour EmBedding-based search in protein space for Ultra-LArge datasets

Usage
-----
  # From FASTA (ProtT5 embedding computed on the fly):
  python nebula.py --query proteins.fasta --database database/ --top-k 10 --output results.tsv

  # From pre-computed embeddings (skips ProtT5 inference entirely):
  python nebula.py --query-embeddings embeddings.npz --database database/ --top-k 10 --output results.tsv

  The .npz file must contain two arrays:
    ids        : 1-D array of string query identifiers (shape N,)
    embeddings : 2-D float32 embedding matrix (shape N × 1024), L2-normalised

Optional metadata filtering (pandas eval syntax):
  --filter "phylum == 'Chordata'"
  --filter "species in ['HUMAN', 'MOUSE']"

For GPU acceleration: --device cuda  (or cuda:0, cuda:1, …)
"""

import argparse
import sys
import time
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

    # --query and --query-embeddings are mutually exclusive; one is required
    qgroup = p.add_mutually_exclusive_group(required=True)
    qgroup.add_argument(
        "--query", "-q",
        metavar="FASTA",
        help="Input protein FASTA file (single or multi-FASTA). ProtT5 embeddings are computed on the fly.",
    )
    qgroup.add_argument(
        "--query-embeddings", "-e",
        metavar="NPZ",
        help=(
            "Pre-computed query embeddings as a NumPy .npz file with two arrays: "
            "'ids' (1-D string array of query identifiers) and "
            "'embeddings' (2-D float32 matrix, shape N×1024, L2-normalised). "
            "Skips ProtT5 inference entirely — useful when query proteins are already "
            "embedded (e.g. they are members of the reference database)."
        ),
    )
    p.add_argument(
        "--database", "-d",
        required=True,
        metavar="DIR",
        help=(
            "Path to the NEBULA database directory, containing one or more "
            "{dataset}.index and {dataset}.parquet pairs."
        ),
    )
    p.add_argument(
        "--datasets",
        metavar="NAME[,NAME...]",
        help=(
            "Search only these datasets of the database directory (comma-separated file "
            "names without extension, e.g. --datasets asgard,protist). Default: every "
            "*.index/*.parquet pair found in --database."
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
    t_start = time.perf_counter()

    # Validate --datasets before the (slow) model load and embedding step
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()] if args.datasets else None
    if datasets:
        from src.searcher import _discover_datasets
        _discover_datasets(Path(args.database), datasets)

    import numpy as np

    # ------------------------------------------------------------------ #
    # 1. Load query embeddings (from FASTA or pre-computed .npz)
    # ------------------------------------------------------------------ #
    if args.query_embeddings:
        # ── Pre-computed embeddings path ──────────────────────────────── #
        t0 = time.perf_counter()
        npz_path = Path(args.query_embeddings)
        print(f"\n[NEBULA] Loading pre-computed embeddings from: {npz_path}", flush=True)
        data = np.load(npz_path, allow_pickle=True)
        seq_ids = list(data["ids"].astype(str))
        emb_matrix = data["embeddings"].astype(np.float32)
        if emb_matrix.shape[0] != len(seq_ids):
            sys.exit(
                f"[ERROR] 'ids' length ({len(seq_ids)}) does not match "
                f"'embeddings' rows ({emb_matrix.shape[0]})."
            )
        query_embeddings = {sid: emb_matrix[i] for i, sid in enumerate(seq_ids)}
        t_embed = time.perf_counter() - t0
        print(
            f"[INFO] {len(seq_ids)} pre-computed embedding(s) loaded "
            f"(dim={emb_matrix.shape[1]}) in {t_embed:.2f}s — ProtT5 inference skipped.",
            flush=True,
        )

    else:
        # ── FASTA path: parse → embed with ProtT5 ────────────────────── #
        from src.utils import parse_fasta, sequence_id

        t0 = time.perf_counter()
        print(f"\n[NEBULA] Reading query sequences from: {args.query}", flush=True)
        records = list(parse_fasta(args.query))
        if not records:
            sys.exit(f"[ERROR] No sequences found in {args.query}.")

        seq_ids   = [sequence_id(hdr) for hdr, _ in records]
        sequences = [seq for _, seq in records]
        print(f"[INFO] {len(sequences)} sequence(s) to process.", flush=True)

        if args.max_seq_length > 0:
            long_mask = [len(s) > args.max_seq_length for s in sequences]
            n_long = sum(long_mask)
            if n_long:
                if args.long_seq_action == "truncate":
                    print(
                        f"[INFO] {n_long} sequence(s) exceed {args.max_seq_length} aa and will be "
                        f"truncated to {args.max_seq_length} aa (--long-seq-action truncate).",
                        flush=True,
                    )
                    sequences = [s[:args.max_seq_length] for s in sequences]
                else:
                    print(
                        f"[INFO] {n_long} sequence(s) exceed {args.max_seq_length} aa and will be "
                        f"excluded from embedding and results (--long-seq-action skip).",
                        flush=True,
                    )
                    seq_ids   = [sid for sid, long in zip(seq_ids, long_mask) if not long]
                    sequences = [s   for s,   long in zip(sequences, long_mask) if not long]
                    print(f"[INFO] {len(sequences)} sequence(s) remaining.", flush=True)
        t_parse = time.perf_counter() - t0

        print(f"\n[NEBULA] Step 1/2 — Generating ProtT5 embeddings …", flush=True)
        from src.embedder import load_model, embed_sequences

        t0 = time.perf_counter()
        tokenizer, model, device_obj = load_model(device=args.device)
        t_load = time.perf_counter() - t0

        t0 = time.perf_counter()
        query_embeddings = embed_sequences(
            seq_ids=seq_ids,
            sequences=sequences,
            tokenizer=tokenizer,
            model=model,
            device=device_obj,
            batch_size=args.embed_batch_size,
        )
        t_embed = time.perf_counter() - t0
        print(f"[TIMING] FASTA parse: {t_parse:.2f}s | model load: {t_load:.2f}s | embedding: {t_embed:.2f}s",
              flush=True)

        del model, tokenizer
        try:
            import torch
            if device_obj.type == "cuda":
                torch.cuda.empty_cache()
        except Exception:
            pass

    # ------------------------------------------------------------------ #
    # 2. FAISS nearest-neighbour search
    # ------------------------------------------------------------------ #
    n_queries = len(seq_ids)
    step_label = "Step 1/1" if args.query_embeddings else "Step 2/2"
    print(f"\n[NEBULA] {step_label} — Searching reference database …", flush=True)
    from src.searcher import search

    t0 = time.perf_counter()
    results_df = search(
        query_embeddings=query_embeddings,
        db_dir=args.database,
        top_k=args.top_k,
        batch_size=args.search_batch_size,
        filter_expr=args.filter_expr,
        datasets=datasets,
    )
    t_search = time.perf_counter() - t0
    print(f"[TIMING] FAISS search: {t_search:.2f}s ({t_search/n_queries*1000:.1f}ms per query)",
          flush=True)

    # ------------------------------------------------------------------ #
    # 3. Save results
    # ------------------------------------------------------------------ #
    t0 = time.perf_counter()
    out_path = Path(args.output)
    results_df.to_csv(out_path, sep="\t", index=False)
    t_write = time.perf_counter() - t0

    t_total = time.perf_counter() - t_start
    print(f"\n[NEBULA] Done. Results written to: {out_path}", flush=True)
    print(f"         {len(results_df):,} hit(s) for {n_queries} quer{'y' if n_queries == 1 else 'ies'}.")
    print(f"[TIMING] Write: {t_write:.2f}s | Total wall time: {t_total:.2f}s "
          f"({t_total/60:.1f}min)", flush=True)


if __name__ == "__main__":
    main()
