#!/usr/bin/env python3
"""
enrich_goa_metadata.py — Enrich GOA_uniprot_2025 rows in the NEBULA parquet
with UniProt accession numbers and full GO annotations (with evidence codes,
GO term descriptions, and GO namespace/category).

Data sources:
  - accessions.json  : {position -> UniProt_accession}  (from FANTASIA-Lite / Zenodo)
  - annotations.json : {position -> [{go_id, category, go_description, evidence_code}]}

Pipeline:
  1. Build {accession -> annotations} from the two JSON files.
  2. Collect entry names (protein_id) from GOA rows in the parquet.
  3. Map entry names -> accessions via UniProt REST API (batch ID mapping).
  4. Join and write new columns to the parquet:
       - uniprot_accession  : e.g. "P68871"
       - go_annotations     : JSON string with full annotation detail
                              (replaces bare GO IDs in go_terms with richer data)

Usage:
  python enrich_goa_metadata.py \\
      --parquet  NEBULA/database/global_flat.parquet \\
      --accessions accessions.json \\
      --annotations annotations.json \\
      [--backup]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests


# ---------------------------------------------------------------------------
# UniProt ID mapping helpers
# ---------------------------------------------------------------------------

UNIPROT_API = "https://rest.uniprot.org/idmapping"


def _submit_id_mapping(ids: list[str]) -> str:
    """Submit a batch ID mapping job and return the job ID."""
    r = requests.post(
        f"{UNIPROT_API}/run",
        data={"from": "UniProtKB_AC-ID", "to": "UniProtKB", "ids": ",".join(ids)},
        timeout=120,
    )
    r.raise_for_status()
    return r.json()["jobId"]


def _poll_job(job_id: str, poll_interval: int = 5) -> None:
    """Wait until the UniProt mapping job is finished."""
    url = f"{UNIPROT_API}/status/{job_id}"
    while True:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        status = r.json()
        if "jobStatus" in status:
            if status["jobStatus"] == "FINISHED":
                return
            if status["jobStatus"] == "ERROR":
                sys.exit(f"[ERROR] UniProt mapping job failed: {status}")
        else:
            # jobStatus key absent means job is complete
            return
        time.sleep(poll_interval)


def _fetch_results(job_id: str) -> dict[str, str]:
    """Fetch results and return {entry_name -> accession}."""
    mapping: dict[str, str] = {}
    url = f"{UNIPROT_API}/results/{job_id}"
    params = {"format": "tsv", "fields": "accession,id", "size": 500}
    while url:
        r = requests.get(url, params=params, timeout=60)
        r.raise_for_status()
        lines = r.text.strip().splitlines()
        for line in lines[1:]:   # skip header
            parts = line.split("\t")
            if len(parts) >= 2:
                from_id, accession = parts[0], parts[1]   # From=submitted, Entry=accession
                mapping[from_id] = accession
        # follow pagination
        link = r.headers.get("Link", "")
        if 'rel="next"' in link:
            url = link.split("<")[1].split(">")[0]
            params = {}
        else:
            url = None
    return mapping


def batch_map_entry_names_to_accessions(
    entry_names: list[str], batch_size: int = 5000
) -> dict[str, str]:
    """
    Map UniProt entry names (e.g. HBB_HUMAN) to accessions (e.g. P68871)
    using the UniProt REST ID mapping API in batches.

    Returns {entry_name -> accession}.
    """
    mapping: dict[str, str] = {}
    total = len(entry_names)
    for i in range(0, total, batch_size):
        batch = entry_names[i : i + batch_size]
        end = min(i + batch_size, total)
        print(f"  Submitting batch {i + 1}–{end} / {total} …", flush=True)
        job_id = _submit_id_mapping(batch)
        _poll_job(job_id)
        batch_result = _fetch_results(job_id)
        mapping.update(batch_result)
        print(f"  Mapped {len(batch_result)} / {len(batch)} in this batch.", flush=True)
    return mapping


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Enrich GOA_uniprot_2025 parquet rows with UniProt accessions and full GO annotations."
    )
    p.add_argument("--parquet", required=True, help="Path to global_flat.parquet")
    p.add_argument("--accessions", required=True, help="Path to accessions.json (position -> accession)")
    p.add_argument("--annotations", required=True, help="Path to annotations.json (position -> GO list)")
    p.add_argument("--backup", action="store_true", help="Backup parquet before overwriting")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    parquet_path = Path(args.parquet)
    acc_path = Path(args.accessions)
    ann_path = Path(args.annotations)

    # ------------------------------------------------------------------
    # 1. Build {accession -> annotation_list} from the two JSON files
    # ------------------------------------------------------------------
    print("[1/4] Loading accessions.json and annotations.json …", flush=True)
    with open(acc_path) as f:
        pos_to_acc: dict[str, str] = json.load(f)
    with open(ann_path) as f:
        pos_to_ann: dict[str, list] = json.load(f)

    acc_to_ann: dict[str, list] = {}
    for pos, acc in pos_to_acc.items():
        if pos in pos_to_ann:
            acc_to_ann[acc] = pos_to_ann[pos]

    print(f"  {len(acc_to_ann):,} accessions with annotations loaded.", flush=True)

    # ------------------------------------------------------------------
    # 2. Load parquet, get GOA entry names
    # ------------------------------------------------------------------
    print(f"\n[2/4] Loading parquet: {parquet_path} …", flush=True)
    df = pd.read_parquet(parquet_path)
    goa_mask = df["dataset"] == "GOA_uniprot_2025"
    goa_entry_names = df.loc[goa_mask, "protein_id"].tolist()
    print(f"  {len(goa_entry_names):,} GOA_uniprot_2025 proteins.", flush=True)

    # ------------------------------------------------------------------
    # 3. Map entry names -> accessions via UniProt API
    # ------------------------------------------------------------------
    print(f"\n[3/4] Mapping entry names to UniProt accessions …", flush=True)
    entry_to_acc = batch_map_entry_names_to_accessions(goa_entry_names)
    mapped = sum(1 for e in goa_entry_names if e in entry_to_acc)
    print(f"  Mapped {mapped:,} / {len(goa_entry_names):,} entry names to accessions.", flush=True)

    unmapped = [e for e in goa_entry_names if e not in entry_to_acc]
    if unmapped:
        print(f"  [WARNING] {len(unmapped):,} entry names could not be mapped:", flush=True)
        for e in unmapped[:10]:
            print(f"    {e}")
        if len(unmapped) > 10:
            print(f"    … and {len(unmapped) - 10} more")

    # ------------------------------------------------------------------
    # 4. Build new columns and update parquet
    # ------------------------------------------------------------------
    print(f"\n[4/4] Enriching parquet …", flush=True)

    # Build lookup: entry_name -> accession, entry_name -> go_annotations JSON
    uniprot_acc_col = []
    go_ann_col = []

    for entry_name in goa_entry_names:
        acc = entry_to_acc.get(entry_name)
        uniprot_acc_col.append(acc)
        if acc and acc in acc_to_ann:
            go_ann_col.append(json.dumps(acc_to_ann[acc]))
        else:
            go_ann_col.append(None)

    acc_series = pd.Series(uniprot_acc_col, index=df.index[goa_mask])
    ann_series = pd.Series(go_ann_col, index=df.index[goa_mask])

    if "uniprot_accession" not in df.columns:
        df["uniprot_accession"] = None
    if "go_annotations" not in df.columns:
        df["go_annotations"] = None

    df.loc[goa_mask, "uniprot_accession"] = acc_series
    df.loc[goa_mask, "go_annotations"] = ann_series

    acc_filled = df.loc[goa_mask, "uniprot_accession"].notna().sum()
    ann_filled = df.loc[goa_mask, "go_annotations"].notna().sum()
    print(f"  uniprot_accession filled: {acc_filled:,} / {len(goa_entry_names):,}", flush=True)
    print(f"  go_annotations filled:    {ann_filled:,} / {len(goa_entry_names):,}", flush=True)

    if args.backup:
        import shutil
        from datetime import datetime
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = parquet_path.with_suffix(f".{ts}.parquet")
        shutil.copy2(parquet_path, backup)
        print(f"  Backup saved: {backup}", flush=True)

    df.to_parquet(parquet_path, index=False)
    print(f"  Parquet saved: {parquet_path}", flush=True)
    print(f"\n[enrich_goa_metadata] Done. Columns now: {df.columns.tolist()}", flush=True)


if __name__ == "__main__":
    main()
