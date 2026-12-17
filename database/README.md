# NEBULA Database

This directory must contain the NEBULA reference database files before running a search.
The database is **not** included in the repository because of its size (about 575 GB in total, 536 GiB).

## Required files

The database uses a multi-index architecture: each dataset is a pair of files,
`{dataset}.index` (FAISS flat inner-product index of L2-normalised ProtT5-XL-UniRef50
1024-d embeddings, so inner product = cosine similarity) and `{dataset}.parquet`
(metadata table; row *i* of the parquet describes vector *i* of the index).
All pairs found in the directory are searched in series and the hits are re-ranked globally.

| Dataset | Proteins | Proteomes | Content |
|---------|----------|-----------|---------|
| `metazoa_prot` | 22,958,197 | 960 | Metazoan proteins |
| `insects_coleoptera` | 7,685,529 | 159 | Beetle proteins |
| `insects_diptera` | 9,048,054 | 244 | Fly and mosquito proteins |
| `insects_hymenoptera` | 5,074,709 | 177 | Bee, wasp and ant proteins |
| `insects_lepidoptera` | 20,967,043 | 653 | Butterfly and moth proteins |
| `insects_others` | 6,895,096 | 131 | Proteins of the remaining insect orders |
| `viridiplantae` | 20,911,437 | 596 | Plant proteins |
| `non_viridiplantae` | 21,227,573 | 1,857 | Fungal proteins |
| `protist` | 22,886,134 | 862 | Protist proteins (EukProt and NCBI) |
| `asgard` | 1,370,240 | 424 | Asgard archaeal proteins |
| `GOA_uniprot_2025` | 121,477 | - | UniProt proteins with experimentally supported GO annotations (not counted in the proteome totals) |
| **Total** | **139,145,489** | **6,063** (without GOA) | 139,024,012 proteins in the 6,063 proteomes + 121,477 GOA proteins |

The 11 pairs add up to 575.5 GB (535.9 GiB).

## Download

The database files are hosted on the Hugging Face Hub: <https://huggingface.co/datasets/MetazomicsLab/Nebula_reference>

Place all `*.index` and `*.parquet` files directly in this `database/` directory.

## Searching only some datasets

NEBULA searches every `{dataset}.index` + `{dataset}.parquet` pair it finds in the directory given with
`--database`. You do not need all eleven datasets, so to search only some of them you can:

1. download only the pairs you need and point `--database` at that directory (or at a folder of symbolic links to them), or
2. keep all the files in one directory and choose the datasets with `--datasets` (comma-separated dataset names = file names without extension):

```bash
python nebula.py --query proteins.fasta --database database/ --datasets viridiplantae,protist
```

Valid names: `metazoa_prot`, `insects_coleoptera`, `insects_diptera`, `insects_hymenoptera`,
`insects_lepidoptera`, `insects_others`, `viridiplantae`, `non_viridiplantae`, `protist`, `asgard`,
`GOA_uniprot_2025`. The indexes of the other datasets are never read. An unknown name stops the program
immediately and lists the available datasets.

## Metadata columns

Columns differ between datasets. Common ones:

| Column | Description |
|--------|-------------|
| `protein_id` | Protein identifier (for `metazoa_prot`, an internal MD5 hash of the sequence) |
| `species` | Species code of the source organism (plant, non-plant and metazoa datasets use `species`/`species_folder`) |
| `go_terms` | GO terms: experimental for `GOA_uniprot_2025`, FANTASIA-predicted for the other datasets |

Dataset-specific columns include `phylum`, `original_id` and `sequence_length` (`metazoa_prot`),
`uniprot_accession` (`GOA_uniprot_2025`), `genome_folder` (`protist`, `asgard`, and the five `insects_*` datasets), `species_folder` (`viridiplantae`, `non_viridiplantae`).
See the main README ("Metadata filtering" and "Output format") for the full list.

These columns can be used with the `--filter` option, for example:

```bash
python nebula.py --query proteins.fasta --database database/ \
    --filter "phylum == 'Chordata'"
```
