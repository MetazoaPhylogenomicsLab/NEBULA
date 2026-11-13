# NEBULA Database

This directory must contain the NEBULA reference database files before running a search.
The database is **not** included in the repository because of its size (~358 GB in total, 334 GiB).

## Required files

The database uses a multi-index architecture: each dataset is a pair of files,
`{dataset}.index` (FAISS flat inner-product index of L2-normalised ProtT5-XL-UniRef50
1024-d embeddings, so inner product = cosine similarity) and `{dataset}.parquet`
(metadata table; row *i* of the parquet describes vector *i* of the index).
All pairs found in the directory are searched in series and the hits are re-ranked globally.

| Dataset | Proteins | Content |
|---------|----------|---------|
| `metazoa_prot` | 22,958,197 | Metazoan proteins |
| `GOA_uniprot_2025` | 121,477 | UniProt proteins with experimentally supported GO annotations |
| `viridiplantae` | 17,092,706 | Plant proteins |
| `non_viridiplantae` | 23,722,085 | Non-plant eukaryote proteins |
| `protist` | 21,356,473 | Protist proteins |
| `asgard` | 1,370,240 | Asgard archaeal proteins |
| **Total** | **86,621,178** | |

A further insect dataset is planned and is not part of the current release.

## Download

> **TODO**: add the download URL here (e.g. Zenodo or other storage link) once the database is publicly hosted.

Place all `*.index` and `*.parquet` files directly in this `database/` directory.

## Metadata columns

Columns differ between datasets. Common ones:

| Column | Description |
|--------|-------------|
| `protein_id` | Protein identifier (for `metazoa_prot`, an internal MD5 hash of the sequence) |
| `species` | Species code of the source organism (plant, non-plant and metazoa datasets use `species`/`species_folder`) |
| `go_terms` | GO terms: experimental for `GOA_uniprot_2025`, FANTASIA-predicted for the other datasets |

Dataset-specific columns include `phylum`, `original_id` and `sequence_length` (`metazoa_prot`),
`uniprot_accession` (`GOA_uniprot_2025`), `ep_folder` (`protist`) and `genome_folder` (`asgard`).
See the main README ("Metadata filtering" and "Output format") for the full list.

These columns can be used with the `--filter` option, for example:

```bash
python nebula.py --query proteins.fasta --database database/ \
    --filter "phylum == 'Chordata'"
```
