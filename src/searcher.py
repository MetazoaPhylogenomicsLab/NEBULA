"""
FAISS-based nearest-neighbour search against the NEBULA reference database.

The database directory is expected to contain one or more dataset pairs:
  - {dataset}.index   : FAISS flat inner-product index (vectors are L2-normalised)
  - {dataset}.parquet : metadata table with at least a 'protein_id' column;
                        rows are in the same order as the FAISS index entries.

All *.index / *.parquet pairs found in the database directory are searched in
series. Results from all datasets are merged and re-ranked by cosine similarity
so that the final top-k per query is globally ranked.

Cosine similarity is computed as the inner product of L2-normalised vectors.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Small epsilon to prevent division by zero during normalisation
_EPS = 1e-12


def _discover_datasets(db_dir: Path, datasets: list[str] | None = None) -> list[tuple[Path, Path]]:
    """
    Scan db_dir for *.index files and return matching (index_path, parquet_path)
    pairs. Warns if a .parquet counterpart is missing.

    If `datasets` is given, only those dataset names (file stems, e.g. "asgard")
    are used; an unknown name stops the program with the list of available datasets.
    """
    index_files = sorted(db_dir.glob("*.index"))
    if datasets:
        available = [p.stem for p in index_files]
        unknown = [d for d in datasets if d not in available]
        if unknown:
            sys.exit(
                f"[ERROR] Unknown dataset(s): {', '.join(unknown)}.\n"
                f"  Available in {db_dir}: {', '.join(available) if available else '(none)'}"
            )
        index_files = [p for p in index_files if p.stem in set(datasets)]
    if not index_files:
        sys.exit(
            f"[ERROR] No *.index files found in {db_dir}.\n"
            "  Download the NEBULA database and place it in the --database directory.\n"
            "  See database/README.md for instructions."
        )
    pairs = []
    for idx_path in index_files:
        pq_path = idx_path.with_suffix(".parquet")
        if not pq_path.is_file():
            print(
                f"[WARNING] Found {idx_path.name} but no matching .parquet — skipping.",
                flush=True,
            )
            continue
        pairs.append((idx_path, pq_path))
    if not pairs:
        sys.exit(f"[ERROR] No valid (*.index + *.parquet) pairs found in {db_dir}.")
    return pairs


def _normalize(x: np.ndarray) -> np.ndarray:
    """L2-normalise rows of a 2-D float32 array."""
    x = x.astype(np.float32, copy=False)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, _EPS)


def _load_index(index_path: Path):
    try:
        import faiss
    except ImportError:
        sys.exit(
            "[ERROR] 'faiss' package not found.\n"
            "  Install with: conda install -c pytorch faiss-cpu\n"
            "  (or faiss-gpu for GPU acceleration)"
        )
    print(f"[INFO] Loading FAISS index from {index_path} …", flush=True)
    index = faiss.read_index(str(index_path))
    print(f"[INFO] Index loaded — {index.ntotal:,} reference proteins.", flush=True)
    return index


def _load_metadata(meta_path: Path) -> pd.DataFrame:
    print(f"[INFO] Loading metadata from {meta_path} …", flush=True)
    df = pd.read_parquet(meta_path)
    print(f"[INFO] Metadata loaded — {len(df):,} rows, columns: {df.columns.tolist()}.", flush=True)
    return df


def _apply_filter(meta: pd.DataFrame, filter_expr: str | None) -> np.ndarray:
    """
    Return a boolean numpy array for rows passing the metadata filter.

    Filter expressions use pandas eval syntax, e.g.:
        "phylum == 'Chordata'"
        "species == 'HUMAN'"
        "dataset == 'GOA_uniprot_2025'"
        "phylum in ['Arthropoda', 'Mollusca']"

    Returns a boolean numpy array aligned with `meta`.
    """
    if filter_expr is None:
        return np.ones(len(meta), dtype=bool)
    try:
        mask = meta.eval(filter_expr).values.astype(bool)
    except Exception as exc:
        sys.exit(
            f"[ERROR] Could not apply filter '{filter_expr}': {exc}\n"
            "  Use pandas eval syntax, e.g.: \"phylum == 'Chordata'\""
        )
    n_pass = int(mask.sum())
    print(
        f"[INFO] Filter '{filter_expr}' keeps {n_pass:,} / {len(meta):,} proteins in this dataset.",
        flush=True,
    )
    return mask


def search(
    query_embeddings: dict[str, np.ndarray],
    db_dir: str | Path,
    top_k: int = 10,
    batch_size: int = 256,
    filter_expr: str | None = None,
    datasets: list[str] | None = None,
    return_vectors: bool = False,
) -> pd.DataFrame:
    """
    Search query embeddings against all datasets in the NEBULA database.

    Parameters
    ----------
    query_embeddings : dict
        Mapping of query_id → 1-D float32 embedding (1024,).
    db_dir : path-like
        Directory containing one or more {dataset}.index / {dataset}.parquet pairs.
    top_k : int
        Number of nearest neighbours to retrieve per query (globally ranked).
    batch_size : int
        Number of queries sent to FAISS at once.
    filter_expr : str or None
        Optional pandas eval expression to pre-filter reference metadata.
        Datasets where no proteins pass the filter are skipped entirely.
    datasets : list of str or None
        Optional dataset names (file stems, e.g. ["asgard", "protist"]) to search;
        by default every index/parquet pair in db_dir is searched.
    return_vectors : bool
        If True, return (df, vectors, rows) instead of df: `vectors` is a float32 array
        aligned with the rows of df (the L2-normalised index vectors of the hits) and
        `rows` a DataFrame with columns `_dataset` and `_row` (row of the hit in its
        dataset). The hit table itself is unchanged.

    Returns
    -------
    pd.DataFrame with one row per (query, hit) pair, columns:
        query_id, hit_protein_id, rank, cosine_similarity,
        + all metadata columns from the dataset parquet (prefixed with 'hit_')
    """
    import faiss

    db_dir = Path(db_dir)
    dataset_pairs = _discover_datasets(db_dir, datasets)

    # Stack and normalise query embeddings once
    query_ids = list(query_embeddings.keys())
    E_query = np.stack([query_embeddings[qid] for qid in query_ids], axis=0)
    E_query = _normalize(E_query)

    all_results: list[dict] = []

    for index_path, meta_path in dataset_pairs:
        dataset_name = index_path.stem
        print(f"\n[INFO] === Dataset: {dataset_name} ===", flush=True)

        # Load metadata and apply filter BEFORE loading the (potentially huge) index
        meta = _load_metadata(meta_path)
        filter_mask = _apply_filter(meta, filter_expr)
        n_pass = int(filter_mask.sum())

        if n_pass == 0:
            print(f"[INFO] No proteins pass filter in '{dataset_name}' — skipping index load.", flush=True)
            continue

        index = _load_index(index_path)

        if len(meta) != index.ntotal:
            sys.exit(
                f"[ERROR] Mismatch in dataset '{dataset_name}': "
                f"FAISS index has {index.ntotal:,} entries but "
                f"metadata has {len(meta):,} rows. Database may be corrupted."
            )

        # Build a restricted sub-index when a filter excludes some rows in this dataset.
        # If every row in this dataset passes the filter (common case: filtering by
        # 'dataset' on a per-dataset file pair), skip reconstruction entirely and
        # search the original index directly.
        if filter_expr is not None and not filter_mask.all():
            restricted_ids = np.where(filter_mask)[0].astype(np.int64)
            try:
                sub_index = faiss.IndexFlatIP(index.d)
                is_contiguous = (
                    restricted_ids[-1] - restricted_ids[0] + 1 == len(restricted_ids)
                    and np.all(np.diff(restricted_ids) == 1)
                )
                if is_contiguous:
                    # Single C-level bulk copy — fast even for millions of rows.
                    sub_vecs = np.array(
                        index.reconstruct_n(int(restricted_ids[0]), len(restricted_ids)),
                        dtype=np.float32,
                    )
                else:
                    # Non-contiguous: one bulk reconstruction of the full index,
                    # then numpy fancy-indexing — still avoids per-vector Python calls.
                    all_vecs = np.array(index.reconstruct_n(0, index.ntotal), dtype=np.float32)
                    sub_vecs = all_vecs[restricted_ids]
                    del all_vecs
                sub_index.add(sub_vecs)
                del sub_vecs
                active_index = sub_index
                active_ids = restricted_ids
                print(
                    f"[INFO] Built filtered sub-index with {sub_index.ntotal:,} proteins.",
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"[WARNING] Could not build filtered sub-index ({exc}); "
                    "filtering will be applied post-search instead.",
                    flush=True,
                )
                active_index = index
                active_ids = np.arange(index.ntotal, dtype=np.int64)
                filter_mask = np.ones(len(meta), dtype=bool)
        else:
            active_index = index
            active_ids = np.arange(index.ntotal, dtype=np.int64)

        k = min(top_k, active_index.ntotal)
        print(
            f"[INFO] Searching {len(query_ids)} quer{'y' if len(query_ids) == 1 else 'ies'} "
            f"against {active_index.ntotal:,} proteins (top-k={k}) …",
            flush=True,
        )

        for start in range(0, E_query.shape[0], batch_size):
            end = min(start + batch_size, E_query.shape[0])
            batch_emb = E_query[start:end]

            sims, idxs = active_index.search(batch_emb, k)

            for i_local in range(batch_emb.shape[0]):
                q_id = query_ids[start + i_local]
                for faiss_row, score in zip(idxs[i_local], sims[i_local]):
                    if faiss_row < 0:
                        continue
                    orig_row = int(active_ids[faiss_row])
                    hit_meta = meta.iloc[orig_row]
                    row = {
                        "query_id": q_id,
                        "hit_protein_id": hit_meta.get("protein_id", orig_row),
                        "cosine_similarity": float(score),
                    }
                    for col in meta.columns:
                        if col != "protein_id":
                            row[f"hit_{col}"] = hit_meta[col]
                    if return_vectors:
                        row["_vec"] = np.asarray(active_index.reconstruct(int(faiss_row)), dtype=np.float32)
                        row["_row"] = orig_row
                        row["_dataset"] = dataset_name
                    all_results.append(row)

        if return_vectors:
            # keep only the best top_k candidates per query so far (stable sort: ties keep
            # their order, exactly as in the final ranking), so memory stays small
            by_q: dict = {}
            for r in all_results:
                by_q.setdefault(r["query_id"], []).append(r)
            keep = set()
            for lst in by_q.values():
                for r in sorted(lst, key=lambda r: -r["cosine_similarity"])[:top_k]:
                    keep.add(id(r))
            all_results = [r for r in all_results if id(r) in keep]   # original order preserved

    if not all_results:
        print("[INFO] No results found across all datasets.", flush=True)
        return (pd.DataFrame(), None, None) if return_vectors else pd.DataFrame()

    df = pd.DataFrame(all_results)

    # Global re-rank: sort by cosine_similarity descending per query, keep top_k
    df = (
        df.sort_values(["query_id", "cosine_similarity"], ascending=[True, False])
        .groupby("query_id", sort=False)
        .head(top_k)
        .reset_index(drop=True)
    )

    # Add rank column (1 = best hit per query)
    df["rank"] = (
        df.groupby("query_id")["cosine_similarity"]
        .rank(method="first", ascending=False)
        .astype(int)
    )

    # Re-order columns: query_id, hit_protein_id, rank, cosine_similarity, then the rest
    fixed = ["query_id", "hit_protein_id", "rank", "cosine_similarity"]
    extras = [c for c in ("_vec", "_row", "_dataset") if c in df.columns]
    rest = [c for c in df.columns if c not in fixed and c not in extras]
    df = df[fixed + rest + extras].sort_values(["query_id", "rank"]).reset_index(drop=True)

    # Expand hit_go_annotations (JSON) into three human-readable columns
    # split by GO namespace, then drop the raw JSON column.
    if "hit_go_annotations" in df.columns:
        import json

        def _expand_go(json_str):
            mf, bp, cc = [], [], []
            if not json_str or (isinstance(json_str, float)):
                return "", "", ""
            try:
                terms = json.loads(json_str)
            except (json.JSONDecodeError, TypeError):
                return "", "", ""
            for t in terms:
                label = f"{t.get('go_id','')} {t.get('go_description','')} [{t.get('evidence_code','')}]"
                cat = t.get("category", "")
                if cat == "F":
                    mf.append(label)
                elif cat == "P":
                    bp.append(label)
                elif cat == "C":
                    cc.append(label)
            return "; ".join(mf), "; ".join(bp), "; ".join(cc)

        expanded = df["hit_go_annotations"].apply(_expand_go)
        df["hit_go_molecular_function"] = expanded.apply(lambda x: x[0])
        df["hit_go_biological_process"] = expanded.apply(lambda x: x[1])
        df["hit_go_cellular_component"] = expanded.apply(lambda x: x[2])
        df.drop(columns=["hit_go_annotations"], inplace=True)

    if return_vectors:
        vectors = np.stack(df["_vec"].to_numpy()).astype(np.float32, copy=False)
        rows = df[["_dataset", "_row"]].copy()
        return df.drop(columns=extras), vectors, rows

    return df
