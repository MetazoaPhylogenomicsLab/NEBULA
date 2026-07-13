# NEBULA Database

This directory must contain the NEBULA reference database files before running a search.

## Required files

| File | Description |
|------|-------------|
| `global_flat.index` | FAISS flat inner-product index of ~95 million ProtT5 embeddings |
| `global_flat.parquet` | Metadata table aligned with the FAISS index rows |

## Download

> **TODO**: Add download URL here (e.g., Zenodo, FTP, cloud storage link) once the database is publicly hosted.

Place both files in this `database/` directory:

```
database/
├── global_flat.index
└── global_flat.parquet
```

## Metadata columns

The parquet file currently contains the following columns:

| Column | Description |
|--------|-------------|
| `protein_id` | Unique protein identifier |
| `phylum` | Taxonomic phylum of the source organism |
| `species` | Species code of the source organism |

These columns can be used for metadata filtering with the `--filter` option. Example:

```bash
python nebula.py --query proteins.fasta --database database/ \
    --filter "phylum == 'Chordata'"
```

## Expanding the database

NEBULA is designed to be extensible. Additional embeddings and metadata can be incorporated by:
1. Computing ProtT5 embeddings for new proteins
2. Adding them to the FAISS index and appending rows to the parquet metadata

See the [NEBULA documentation](../README.md) for details.
