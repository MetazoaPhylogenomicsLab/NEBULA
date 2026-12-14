"""
Write the embeddings (vectors) of the search hits to disk.

Two formats (--embeddings-format):

npz  Same layout as the documented --query-embeddings input, so the file can be fed back
     into NEBULA: arrays `ids` (one unique id per hit row) and `embeddings` (float32, N x 1024,
     L2-normalised, the vectors stored in the index). Extra arrays aligned row by row with the
     hit table: query_id, rank, hit_protein_id, hit_dataset, hit_row, cosine_similarity.

h5   Same layout as the NEBULA embedding files (one dataset per protein, float16 vector of 1024
     values, attribute `original_id`). Key = "<dataset>:<row>" (row of the dataset's index/parquet),
     written once per protein; attributes list the queries that retrieved it (query_ids, ranks,
     cosines). The values are the L2-normalised index vectors rounded to float16.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def infer_format(path: str, fmt: str | None) -> str:
    """Return 'npz' or 'h5': the explicit format, else from the file extension, else 'npz'."""
    if fmt:
        return fmt
    return "h5" if str(path).lower().endswith((".h5", ".hdf5")) else "npz"


def write_hit_embeddings(df: pd.DataFrame, vectors: np.ndarray, rows: pd.DataFrame, path: str, fmt: str) -> None:
    """
    df       hit table (one row per query/hit pair, as written to the TSV)
    vectors  float32 array (len(df), 1024), aligned with df
    rows     DataFrame with columns `_dataset` and `_row`, aligned with df
    """
    path = Path(path)
    ds = np.array(rows["_dataset"].astype(str).tolist(), dtype=str)
    rw = rows["_row"].to_numpy(dtype=np.int64)
    qid = np.array(df["query_id"].astype(str).tolist(), dtype=str)
    rank = df["rank"].to_numpy(dtype=np.int64)
    pid = np.array(df["hit_protein_id"].astype(str).tolist(), dtype=str)
    cos = df["cosine_similarity"].to_numpy(dtype=np.float32)

    if fmt == "npz":
        ids = np.array([f"{q}|{r}|{p}" for q, r, p in zip(qid, rank, pid)], dtype=str)
        np.savez(
            path,
            ids=ids,
            embeddings=np.ascontiguousarray(vectors, dtype=np.float32),
            query_id=qid, rank=rank, hit_protein_id=pid, hit_dataset=ds, hit_row=rw,
            cosine_similarity=cos,
        )
        return

    import h5py

    by_key: dict[str, dict] = {}
    for i in range(len(df)):
        key = f"{ds[i]}:{rw[i]}"
        e = by_key.setdefault(key, {"i": i, "q": [], "r": [], "c": []})
        e["q"].append(str(qid[i])); e["r"].append(int(rank[i])); e["c"].append(float(cos[i]))
    with h5py.File(path, "w") as f:
        f.attrs["description"] = (
            "NEBULA hit embeddings: one dataset per hit protein (key = '<dataset>:<row>'), "
            "float16, L2-normalised index vectors; attributes give the retrieving queries."
        )
        for key, e in by_key.items():
            i = e["i"]
            d = f.create_dataset(key, data=vectors[i].astype(np.float16))
            d.attrs["original_id"] = str(pid[i])
            d.attrs["dataset"] = str(ds[i])
            d.attrs["row_index"] = int(rw[i])
            d.attrs["query_ids"] = np.array([str(x) for x in e["q"]], dtype=h5py.string_dtype())
            d.attrs["ranks"] = np.array(e["r"], dtype=np.int64)
            d.attrs["cosines"] = np.array(e["c"], dtype=np.float32)
