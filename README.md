# NEBULA

<p align="center">
  <img src="nebula_logo.png" alt="NEBULA logo" width="300"/>
</p>

**Nearest-neighbour EmBedding-based search in protein space for Ultra-LArge datasets**

NEBULA is a command-line tool that takes one or more protein sequences as input, encodes them with the [ProtT5](https://github.com/agemagician/ProtTrans) protein language model, and retrieves the most similar proteins in the embedding space from a precomputed reference database of ~139 million proteins from 6,063 proteomes in eleven datasets (metazoa, insects, plants, fungi, protists, Asgard archaea and UniProt proteins with experimental GO annotations). Similarity search is powered by [FAISS](https://github.com/facebookresearch/faiss), enabling fast retrieval in seconds.

Think of it as a BLAST-like tool that operates in embedding space rather than sequence space — it can find functionally or evolutionarily related proteins even when sequence similarity is too low for traditional alignment methods.

---

## Table of contents

1. [Requirements](#requirements)
2. [Installation](#installation)
3. [Download the database](#download-the-database)
4. [Quick start](#quick-start)
   - [Preparing the input FASTA](#preparing-the-input-fasta)
5. [Full usage — nebula.py](#full-usage--nebulapy)
6. [Output format](#output-format)
7. [Metadata filtering](#metadata-filtering)
8. [Performance tips](#performance-tips)
9. [How it works](#how-it-works)
10. [Expanding the database](#expanding-the-database)
    - [add_seqs_to_database.py](#add_seqs_to_databasepy----new-sequences-fasta-input)
    - [add_embeddings_to_database.py](#add_embeddings_to_databasepy----pre-computed-embeddings-hdf5-input)
    - [batch_add_species_dir.py](#batch_add_species_dirpy----bulk-add-a-directory-of-per-species-hdf5-files)
    - [split_database.py](#split_databasepy----split-a-monolithic-database-into-per-dataset-files)
11. [Citation](#citation)

---

## Requirements

- Linux or macOS (Windows via WSL2)
- [Conda / Miniconda](https://docs.conda.io/en/latest/miniconda.html) — strongly recommended for managing dependencies
- ~5 GB disk space for the ProtT5 model (downloaded automatically on first run)
- Disk space for the NEBULA database files (see [Download the database](#download-the-database))
- A GPU is **optional but strongly recommended** for embedding large sets of query sequences. CPU works fine for small inputs (< ~100 sequences).
- **`transformers` ≥ 4.x and 5.x are both supported.** The legacy `batch_encode_plus` API was removed in transformers 5.0; NEBULA uses the current `tokenizer(...)` call syntax and is compatible with all recent versions.

---

## Installation

### Step 1 — Clone the repository

```bash
git clone https://github.com/your-org/NEBULA.git
cd NEBULA
```

### Step 2 — Create the conda environment

This is the recommended installation method. It installs PyTorch, FAISS, and all other dependencies in an isolated environment.

```bash
conda env create -f environment.yml
conda activate nebula
```

The environment is named `nebula`. Activate it every time before using NEBULA:

```bash
conda activate nebula
```

**GPU vs CPU:**
The default `environment.yml` installs the GPU-enabled version of FAISS and PyTorch with CUDA 12.6.
If you do **not** have a GPU, open `environment.yml` in a text editor before running the command above and make two changes:

```yaml
# Remove or comment out this line:
- pytorch-cuda=12.6

# Change this line:
- faiss-gpu>=1.7.4
# to:
- faiss-cpu>=1.7.4
```

Then run `conda env create -f environment.yml` as normal.

### Alternative — pip (CPU only)

If you prefer pip over conda, you can install most dependencies with:

```bash
pip install -r requirements.txt
```

FAISS cannot be installed via pip and must be installed separately:

```bash
# CPU version
conda install -c pytorch faiss-cpu

# GPU version
conda install -c pytorch faiss-gpu
```

---

## Download the database

NEBULA requires database files that are **not included in this repository** due to their size.
The database uses a **multi-index architecture**: each dataset is stored as a pair of files
(`{dataset}.index` + `{dataset}.parquet`). All pairs are discovered and searched automatically
when you run NEBULA — no configuration needed.

Download the database files (22 files, 575.5 GB in total; sizes below are approximate). Place the files in the `database/` directory:

```
database/
├── metazoa_prot.index           ← 22.96 M metazoan proteins (~94 GB)
├── metazoa_prot.parquet         ← metadata (~1.9 GB)
├── insects_coleoptera.index     ← 7.69 M beetle proteins (~31 GB)
├── insects_coleoptera.parquet   ← metadata (~0.26 GB)
├── insects_diptera.index        ← 9.05 M fly and mosquito proteins (~37 GB)
├── insects_diptera.parquet      ← metadata (~0.32 GB)
├── insects_hymenoptera.index    ← 5.07 M bee, wasp and ant proteins (~21 GB)
├── insects_hymenoptera.parquet  ← metadata (~0.19 GB)
├── insects_lepidoptera.index    ← 20.97 M butterfly and moth proteins (~86 GB)
├── insects_lepidoptera.parquet  ← metadata (~0.77 GB)
├── insects_others.index         ← 6.90 M proteins of the remaining insect orders (~28 GB)
├── insects_others.parquet       ← metadata (~0.23 GB)
├── viridiplantae.index          ← 20.91 M plant proteins (~86 GB)
├── viridiplantae.parquet        ← metadata (~0.61 GB)
├── non_viridiplantae.index      ← 21.23 M fungal proteins (~87 GB)
├── non_viridiplantae.parquet    ← metadata (~0.62 GB)
├── protist.index                ← 22.89 M protist proteins (~94 GB)
├── protist.parquet              ← metadata (~0.57 GB)
├── asgard.index                 ← 1.37 M Asgard archaeal proteins (~5.6 GB)
├── asgard.parquet               ← metadata (~0.03 GB)
├── GOA_uniprot_2025.index       ← 121 K UniProt proteins with experimental GO annotations (~0.5 GB)
├── GOA_uniprot_2025.parquet     ← metadata (~0.02 GB)
└── README.md
```

NEBULA searches **every** `{dataset}.index` + `{dataset}.parquet` pair it finds in the directory given with
`--database`. You do not need all eleven datasets, so to search only some of them you can:

1. download only the pairs you need and point `--database` at that directory (or at a folder of symbolic links to them), or
2. keep all the files in one directory and choose the datasets with `--datasets` (see [Optional arguments](#optional-arguments)).

> **Download:** the database files are hosted on the Hugging Face Hub: <https://huggingface.co/datasets/MetazomicsLab/Nebula_reference>

Once downloaded, verify the files are in place:

```bash
ls -lh database/
# Should show *.index and *.parquet pairs for each dataset
```

---

## Quick start

After installation and downloading the database, run NEBULA on the provided example:

```bash
conda activate nebula

python nebula.py \
    --query example/example.fasta \
    --database database/ \
    --top-k 10 \
    --output results.tsv
```

This will:
1. Embed the sequences in `example/example.fasta` using ProtT5
2. Search the NEBULA reference database for the 10 most similar proteins per query
3. Write results to `results.tsv`

On first run, the ProtT5 model (~5–6 GB) is downloaded automatically from HuggingFace. This only happens once; the model is cached locally for subsequent runs.

---

### Preparing the input FASTA

**Query FASTA files must not contain the stop-codon symbol `*` anywhere** (many proteome files end every sequence with `*`). ProtT5 does not know this symbol: its tokenizer turns it into an unknown token, which changes the embedding. In a test on 10 proteins, the cosine similarity between the embedding of a sequence with a trailing `*` and the stored database vector of the same protein was 0.995, against 1.000 when the `*` was removed. The same applies to sequences that you add to the database with `add_seqs_to_database.py`.

Remove the symbol with the filter script before running NEBULA:

```bash
python clean_fasta.py --input proteins.faa --output proteins_clean.faa
python nebula.py --query proteins_clean.faa --database database/ --top-k 10 --output results.tsv
```

`clean_fasta.py` copies the headers unchanged, deletes every `*` from the sequences (gzip input is read directly), drops records that are empty after cleaning and prints a summary. A `*` inside a sequence (an internal stop codon) is deleted as well, which joins the residues on both sides; the summary reports how many records had one, so that you can check them. The example file `example/example.fasta` already has no `*`.

---

## Full usage — nebula.py

```
# From FASTA (ProtT5 embeddings computed on the fly):
python nebula.py --query <FASTA> --database <DIR> [options]

# From pre-computed embeddings (skips ProtT5 inference entirely):
python nebula.py --query-embeddings <NPZ> --database <DIR> [options]
```

`--query` and `--query-embeddings` are mutually exclusive; exactly one is required.

### Query input (mutually exclusive)

| Argument | Short | Description |
|----------|-------|-------------|
| `--query` | `-q` | Input protein FASTA file (single or multi-FASTA). ProtT5 embeddings are computed on the fly. |
| `--query-embeddings` | `-e` | Pre-computed query embeddings as a NumPy `.npz` file. Must contain two arrays: `ids` (1-D string array of query identifiers) and `embeddings` (2-D `float32` matrix, shape `N × 1024`, L2-normalised). Skips ProtT5 inference entirely — useful when query proteins are already embedded (e.g. they are members of the reference database). |

### Required argument

| Argument | Short | Description |
|----------|-------|-------------|
| `--database` | `-d` | Path to the directory containing the database files (`*.index` + `*.parquet` pairs). All pairs found in this directory are searched, unless `--datasets` is given. |

### Optional arguments

| Argument | Short | Default | Description |
|----------|-------|---------|-------------|
| `--top-k` | `-k` | `10` | Number of nearest neighbours to retrieve per query sequence. |
| `--output` | `-o` | `nebula_results.tsv` | Path for the output TSV file. |
| `--filter` | `-f` | — | Metadata filter expression (see [Metadata filtering](#metadata-filtering)). |
| `--datasets` | | all | Search only these datasets of the database directory: comma-separated dataset names, i.e. the file names in `--database` without extension (for example `--datasets viridiplantae,protist`). Valid names: `metazoa_prot`, `insects_coleoptera`, `insects_diptera`, `insects_hymenoptera`, `insects_lepidoptera`, `insects_others`, `viridiplantae`, `non_viridiplantae`, `protist`, `asgard`, `GOA_uniprot_2025`. The other indexes are never read. An unknown name stops the program immediately and lists the available datasets. |
| `--save-hit-embeddings` | | — | Also write the embeddings of the hits (the L2-normalised vectors stored in the index) to this file, aligned with the hit table; see [Saving the embeddings of the hits](#saving-the-embeddings-of-the-hits). The TSV is unchanged. |
| `--embeddings-format` | | `npz` | Layout of `--save-hit-embeddings`: `npz` or `h5`. If omitted, a file ending in `.h5` / `.hdf5` selects `h5`, anything else `npz`. |
| `--device` | | `cpu` | Device for ProtT5 inference: `cpu`, `cuda` (any GPU), or `cuda:0` / `cuda:1` for a specific GPU. Ignored when `--query-embeddings` is used. |
| `--embed-batch-size` | | `4` | Maximum number of sequences per forward pass. Sequences are sorted by length and grouped by a residue budget before batching, so this is a ceiling — long sequences automatically form smaller groups. The default of 4 is safe for 12 GB VRAM. Increase to 8–16 if you have >24 GB VRAM. Ignored when `--query-embeddings` is used. |
| `--max-seq-length` | | `0` | Length threshold in amino acids for long-sequence handling (0 = disabled). On a 12 GB GPU, sequences longer than ~3,000 aa can cause CUDA out-of-memory errors. Use together with `--long-seq-action`. Ignored when `--query-embeddings` is used. |
| `--long-seq-action` | | `truncate` | What to do with sequences that exceed `--max-seq-length`. `truncate`: keep the first N amino acids and embed the shortened sequence (result reflects the N-terminal portion only). `skip`: exclude the sequence entirely — it will not appear in the output. Has no effect if `--max-seq-length` is not set. Ignored when `--query-embeddings` is used. |
| `--search-batch-size` | | `256` | Number of query vectors sent to FAISS per batch. |

### Examples

**Basic search, return top 5 hits:**
```bash
python nebula.py -q my_proteins.fasta -d database/ -k 5
```

**Use a GPU for faster embedding:**
```bash
python nebula.py -q my_proteins.fasta -d database/ --device cuda
```

**Save results to a specific file:**
```bash
python nebula.py -q my_proteins.fasta -d database/ -o my_results.tsv
```

**Search only some datasets (the other indexes are not read):**
```bash
python nebula.py -q my_proteins.fasta -d database/ --datasets viridiplantae,protist
```

**Filter to only return hits from a specific phylum:**
```bash
python nebula.py -q my_proteins.fasta -d database/ --filter "phylum == 'Chordata'"
```

**Combine options:**
```bash
python nebula.py \
    --query my_proteins.fasta \
    --database database/ \
    --top-k 20 \
    --filter "phylum == 'Arthropoda'" \
    --device cuda \
    --output arthropod_hits.tsv
```

---

## Output format

Results are written as a tab-separated values (TSV) file. Each row represents one (query, hit) pair. Queries with multiple hits appear on multiple consecutive rows, sorted by rank.

| Column | Description |
|--------|-------------|
| `query_id` | Query protein identifier — the part of the FASTA header before the first space. |
| `hit_protein_id` | Identifier of the matching protein in the NEBULA database. For `metazoa_prot` proteins this is an internal MD5 hash; for `GOA_uniprot_2025` proteins this is the UniProt entry name (e.g. `HBB_HUMAN`); for `viridiplantae` / `non_viridiplantae` proteins this is the source transcript/mRNA ID (e.g. `rna-XM_057616715.1`); for `protist` proteins this is the EP-folder-prefixed protein ID (e.g. `EP00002_Diphylleia_rotans_P005639`). |
| `rank` | Hit rank for this query (1 = most similar, up to `--top-k`). |
| `cosine_similarity` | Cosine similarity between the query and hit embeddings. Ranges from 0 (unrelated) to 1 (identical). |
| `hit_phylum` | Taxonomic phylum of the organism the hit protein comes from. Populated for `metazoa_prot` proteins only. |
| `hit_species` | Species code of the organism the hit protein comes from (e.g. `HUMAN`, `MOUSE`, `DROME`). Populated for `metazoa_prot` and `GOA_uniprot_2025`. |
| `hit_species_folder` | Species folder name as imported from the source directory (e.g. `Actinidia_eriantha`). Populated for `viridiplantae` / `non_viridiplantae` only — a placeholder until proper taxonomy metadata is added. |
| `hit_genome_folder` | Genome (or proteome) folder identifier of the source genome: an EukProt code (e.g. `EP00002`) or a species folder name (e.g. `Babesia_bigemina`) for `protist`; an Asgard genome code (e.g. `ASG001`) for `asgard`; a species folder name (e.g. `Cupido_minimus`) for the insect datasets. Populated for `protist`, `asgard` and the insect datasets only. |
| `hit_dataset` | Source dataset: `metazoa_prot`, `GOA_uniprot_2025`, `viridiplantae`, `non_viridiplantae`, `protist`, or `asgard`. |
| `hit_uniprot_accession` | UniProt accession number (e.g. `P68871`). Populated for `GOA_uniprot_2025` proteins; empty for other datasets. |
| `hit_original_id` | Original transcript or contig ID of the matching protein (e.g. `AAEG1_DN0_c0_g2531_i1.p1`). Populated for `metazoa_prot` proteins only — use this to cross-reference hits back to the source assembly. |
| `hit_sequence_length` | Length of the matching protein in amino acids. Populated for `metazoa_prot` proteins only. |
| `hit_go_terms` | Comma-separated GO term IDs (e.g. `GO:0005829,GO:0005833`). Populated for all datasets. For `GOA_uniprot_2025` these are experimentally verified; for all other datasets these are FANTASIA-predicted GO terms. |
| `hit_go_molecular_function` | Molecular function GO terms, semicolon-separated. Format: `GO:XXXXXXX term name [evidence_code]`. Only for `GOA_uniprot_2025` proteins (full annotation detail with evidence codes is not yet available for plant datasets). |
| `hit_go_biological_process` | Biological process GO terms, semicolon-separated. Format: `GO:XXXXXXX term name [evidence_code]`. Only for `GOA_uniprot_2025` proteins. |
| `hit_go_cellular_component` | Cellular component GO terms, semicolon-separated. Format: `GO:XXXXXXX term name [evidence_code]`. Only for `GOA_uniprot_2025` proteins. |

Example output (first few rows, columns truncated for readability):

```
query_id             hit_protein_id      rank  cosine_similarity  hit_phylum  hit_species  hit_dataset        hit_uniprot_accession  hit_go_terms                    hit_go_molecular_function            hit_go_biological_process            hit_go_cellular_component
sp|P68871|HBB_HUMAN  HBB_HUMAN           1     0.9999                         HUMAN        GOA_uniprot_2025   P68871                 GO:0005833,GO:0015671,...       GO:0019825 oxygen binding [IDA]      GO:0015671 oxygen transport [IDA]     GO:0005833 hemoglobin complex [IDA]
sp|P68871|HBB_HUMAN  HBD_HUMAN           2     0.9967                         HUMAN        GOA_uniprot_2025   P02042                 GO:0015671,...                                                        GO:0015671 oxygen transport [IDA]
sp|P68871|HBB_HUMAN  209d686939d0b8      3     0.9941             Chordata    UAFR1        metazoa_prot
sp|P68871|HBB_HUMAN  EP00002_Diphy_P001  4     0.8712                                      protist                                   GO:0005488,GO:0003677,...
```

Columns not shown for hits from a given dataset are empty (e.g. `hit_phylum` is only populated for `metazoa_prot`; `hit_go_molecular_function` / `hit_go_biological_process` / `hit_go_cellular_component` are only expanded for `GOA_uniprot_2025`).

---

### Saving the embeddings of the hits

`--save-hit-embeddings FILE` writes the vectors of the hits next to the hit table (the TSV is not changed). The
vectors are the L2-normalised ones stored in the index. `--embeddings-format` selects the layout:

```bash
python nebula.py -q my_proteins.fasta -d database/ -k 10 --save-hit-embeddings hit_embeddings.npz
python nebula.py -q my_proteins.fasta -d database/ -k 10 --save-hit-embeddings hit_embeddings.h5
```

**`npz` (default)** — same layout as `--query-embeddings`, so the file can be fed back into NEBULA to search with the hits:

| Array | Description |
|-------|-------------|
| `ids` | One unique identifier per hit row: `<query_id>\|<rank>\|<hit_protein_id>`. |
| `embeddings` | `float32` matrix, shape `N × 1024`, L2-normalised. |
| `query_id`, `rank`, `hit_protein_id`, `cosine_similarity` | The same values as in the TSV, row by row. |
| `hit_dataset`, `hit_row` | Dataset (file name without extension) and 0-based row of the hit in `{dataset}.index` / `{dataset}.parquet`. |

**`h5`** — same layout as the NEBULA embedding files: one HDF5 dataset per hit protein, `float16`, 1,024 values, with the
protein identifier in the attribute `original_id`. The key is `<dataset>:<row>` (row as above); a protein retrieved by several
queries is written once, and its attributes `query_ids`, `ranks` and `cosines` list the queries that retrieved it. The values
are the normalised index vectors rounded to `float16` (differences below 1e-3), not the unnormalised vectors of the original
embedding files.

---

## Metadata filtering

The `--filter` option lets you restrict the search to a specific subset of the reference database based on protein metadata. Only proteins that match the filter are included in the results.

Filters are written using [pandas eval syntax](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.eval.html).

**Available metadata columns** (current database):

| Column | Example values | Description |
|--------|---------------|-------------|
| `phylum` | `'Chordata'`, `'Arthropoda'`, `'Mollusca'` | Taxonomic phylum (metazoa_prot and the insects_* datasets) |
| `order` | `'Diptera'`, `'Lepidoptera'` | Taxonomic order (insects_* datasets only) |
| `family` | `'Acroceridae'`, `'Bombyliidae'` | Taxonomic family (insects_* datasets only) |
| `ncbi_taxid` | `210248`, `3380438` | NCBI taxonomy ID of the species (insects_* datasets only) |
| `species` | `'HUMAN'`, `'DROME'`, `'CAEEL'` | Species code (metazoa_prot, GOA_uniprot_2025) or species name, e.g. `'Acrocera orbiculus'` (insects_* datasets) |
| `original_id` | `'AAEG1_DN0_c0_g2531_i1.p1'` | Original transcript/contig ID (metazoa_prot and the insects_* datasets) |
| `sequence_length` | `4887`, `312` | Protein length in amino acids (metazoa_prot and the insects_* datasets) |
| `species_folder` | `'Actinidia_eriantha'`, `'Abortiporus_biennis'` | Source species folder name (viridiplantae, non_viridiplantae only) |
| `genome_folder` | `'EP00002'`, `'Babesia_bigemina'`, `'ASG001'`, `'Cupido_minimus'` | Genome (or proteome) folder identifier: EukProt code or species folder name (protist), Asgard genome code (asgard), species folder name (insect datasets) |
| `dataset` | `'metazoa_prot'`, `'insects_coleoptera'`, `'insects_diptera'`, `'insects_hymenoptera'`, `'insects_lepidoptera'`, `'insects_others'`, `'viridiplantae'`, `'non_viridiplantae'`, `'protist'`, `'asgard'`, `'GOA_uniprot_2025'` | Source dataset (to search only some datasets use `--datasets`, which is faster than filtering on this column) |
| `uniprot_accession` | `'P68871'`, `'Q9ESE0'` | UniProt accession (GOA_uniprot_2025 only) |
| `go_terms` | `'GO:0005829,GO:0005833'` | Comma-separated GO IDs (all datasets; experimental annotations in GOA_uniprot_2025, FANTASIA predictions in the others) |
| `go_annotations` | JSON string | Internal full annotation store — expanded into readable columns in output (GOA_uniprot_2025 only; not recommended for filtering) |

**Filter examples:**

```bash
# Hits from a single phylum
--filter "phylum == 'Chordata'"

# Hits from multiple phyla
--filter "phylum in ['Arthropoda', 'Mollusca', 'Annelida']"

# Hits from a specific species
--filter "species == 'DROME'"

# Hits from several species
--filter "species in ['HUMAN', 'MOUSE', 'RATNO']"

# Hits from a specific protist EP folder
--filter "genome_folder == 'EP00002'"

# Hits from a specific Asgard genome
--filter "genome_folder == 'ASG001'"

# Hits from a specific plant species folder
--filter "species_folder == 'Actinidia_eriantha'"
```

> **To search only some whole datasets** (for example only plants and protists) use `--datasets` instead of filtering on the `dataset` column: the indexes of the other datasets are then never read.

> **Note:** Filter values are case-sensitive and must match exactly how they appear in the database. String values must be enclosed in single quotes inside the expression.

When a filter excludes some rows in a dataset, NEBULA builds a restricted sub-index containing only the matching proteins before searching, so all returned hits are guaranteed to satisfy the filter. When a filter matches **every** row in a dataset (e.g. filtering by `dataset` on a per-dataset file pair, where the whole file already shares that value), NEBULA skips sub-index construction entirely and searches the original index directly — avoiding unnecessary vector reconstruction on large datasets.

---

## Performance tips

| Situation | Recommendation |
|-----------|---------------|
| Embedding is slow | Use `--device cuda` if a GPU is available. Embedding is the bottleneck for large inputs. |
| Out of GPU memory | NEBULA sorts sequences by length before batching and uses a residue budget per batch, so short and long sequences are never mixed in the same forward pass. On a 12 GB GPU, the default `--embed-batch-size 4` handles sequences up to ~3,000 aa safely. For sequences longer than ~3,000 aa, set `--max-seq-length 3000` — typically fewer than 50 sequences per proteome exceed this limit; they will be truncated or skipped while the rest run at full batch size. |
| Long sequences — truncate vs skip | `--long-seq-action truncate` (default): keep the first N amino acids and embed the shortened sequence. The result reflects the N-terminal portion only — suitable when relevant domains are likely within the first 5,000 residues, which covers the vast majority of proteins. `--long-seq-action skip`: exclude the sequence entirely from embedding and results. Use this when you prefer no result over a potentially incomplete one. |
| Persistent GPU memory fragmentation | Set `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before running. Reduces OOM errors from memory fragmentation without affecting results. |
| Many query sequences (> 1,000) | Increase `--search-batch-size` to 512 or 1024 for faster FAISS search. |
| Searching against a subset of the DB | Use `--datasets` (e.g. `--datasets GOA_uniprot_2025`). Only those indexes are read — saves RAM and disk reading time (a search of all eleven indexes is limited by reading 575 GB from disk). `--filter "dataset == '...'"` gives the same hits but first reads the metadata of every dataset. |
| First run is slow | The ProtT5 model (~5–6 GB) is downloaded on first use. Subsequent runs use the local cache. |
| Gzip-compressed input | NEBULA accepts both plain FASTA and gzip-compressed FASTA (`.gz` / `.gzip`) directly — no need to decompress first. |

---

## How it works

```
Input FASTA
    │
    ▼
[1] ProtT5 Embedding
    Sequences are encoded by the ProtT5-XL-UniRef50 model
    (Rostlab/prot_t5_xl_uniref50). The full encoder-decoder model is loaded;
    only the encoder is used at inference time. The embedding approach follows
    the implementation in FANTASIA-Lite (https://github.com/CBBIO/FANTASIA-Lite),
    developed by Ana M. Rojas and Àlex Domínguez Rodríguez (CSIC / UPO).
    Each protein → mean-pooled per-residue representation → 1024-dim vector.

    Preprocessing: ambiguous residues {U, Z, O, B} are replaced with X before
    tokenisation. The input FASTA must not contain '*' (see "Preparing the input FASTA"). This is compatible with the bio-embeddings tool used to build
    the reference database vectors.
    │
    ▼
[2] L2 Normalisation
    Query vectors are normalised to unit length so that inner product = cosine similarity.
    │
    ▼
[3] Multi-index FAISS Search (one dataset at a time)
    NEBULA discovers all *.index / *.parquet pairs in the database directory.
    For each dataset:
      a. Load the parquet and apply --filter (if set). Skip this dataset's index
         entirely if no proteins pass the filter — saving RAM.
      b. Search the FAISS flat inner-product index with the normalised query vectors.
      c. Collect top-k hits with cosine similarity scores and metadata.
    All datasets are searched in series; results are merged and globally re-ranked
    by cosine similarity so the final top-k per query is the best across all datasets.
    │
    ▼
[4] Metadata Join + GO expansion
    FAISS row indices are mapped to protein metadata
    (protein_id, phylum, species, …) from each dataset's parquet.
    GO annotation JSON is expanded into three readable columns
    (molecular function, biological process, cellular component).
    │
    ▼
Output TSV
```

---

## Expanding the database

NEBULA is modular and designed to grow. There are three scripts for adding proteins to the reference database depending on what you have:

| Situation | Script |
|-----------|--------|
| You have a FASTA file and want NEBULA to compute embeddings | `add_seqs_to_database.py` |
| You already have embeddings in a single HDF5 file (e.g. from bio-embeddings / FANTASIA) | `add_embeddings_to_database.py` |
| You have many pre-computed HDF5 files, one per species, in sub-folders of a directory | `batch_add_species_dir.py` |

Each script writes to a **dedicated pair of files** for the dataset (`{dataset}.index` + `{dataset}.parquet`). If those files do not exist yet, they are created automatically. Existing datasets are never modified when adding a new one.

---

### `add_seqs_to_database.py` — new sequences (FASTA input)

Computes ProtT5 embeddings on the fly and adds them to the database.

```
python add_seqs_to_database.py --fasta <FASTA> --database <DIR> --dataset <NAME> [metadata options] [options]
```

### Required arguments

| Argument | Short | Description |
|----------|-------|-------------|
| `--fasta` | `-f` | FASTA file with the new protein sequences to add. |
| `--database` | `-d` | Path to the NEBULA database directory. |
| `--dataset` | | Label for this set of proteins (e.g. `my_new_genome`). Determines the output filenames (`{dataset}.index`, `{dataset}.parquet`) and is stored in the metadata for use with `--filter`. |

### Metadata arguments

You need to tell the script something about the new proteins. There are two ways to do this (they can be combined):

| Argument | Short | Description |
|----------|-------|-------------|
| `--metadata` | `-m` | A CSV or TSV file with a `protein_id` column (matching the FASTA sequence IDs) and any additional metadata columns (`phylum`, `species`, etc.). Use this when proteins come from multiple organisms or have varying metadata. |
| `--phylum` | | Taxonomic phylum applied to all sequences in the FASTA (e.g. `Chordata`). |
| `--species` | | Species code applied to all sequences in the FASTA (e.g. `HUMAN`). |

When both `--metadata` and flags are provided, the metadata file takes priority for any protein_id it contains; the flags are used as fallback for the rest.

### Other options

| Argument | Default | Description |
|----------|---------|-------------|
| `--device` | `cpu` | PyTorch device for ProtT5 inference: `cpu`, `cuda`, or `cuda:0`. |
| `--embed-batch-size` | `16` | Sequences per embedding batch (reduce if out of memory). |
| `--backup` | off | Create timestamped backups of the index and parquet before modifying them. Strongly recommended. |
| `--skip-duplicates` | on | Skip sequences whose `protein_id` already exists in the database (default). |
| `--no-skip-duplicates` | | Force-add sequences even if their ID already exists. |

### Examples

**Add all proteins from a single genome (same phylum and species for all):**
```bash
python add_seqs_to_database.py \
    --fasta new_genome.fasta \
    --database database/ \
    --dataset xenopus_tropicalis \
    --phylum Chordata \
    --species XENTR \
    --backup
```

**Add proteins from multiple sources using a metadata file:**
```bash
python add_seqs_to_database.py \
    --fasta new_proteins.fasta \
    --database database/ \
    --dataset my_dataset \
    --metadata new_proteins_meta.tsv
```

**Use a GPU and create backups before modifying the database:**
```bash
python add_seqs_to_database.py \
    --fasta new_genome.fasta \
    --database database/ \
    --dataset drosophila_melanogaster \
    --phylum Arthropoda \
    --species DROME \
    --device cuda \
    --backup
```

### Metadata file format

The metadata file (CSV or TSV, auto-detected by extension) must have at least a `protein_id` column whose values match the sequence identifiers in the FASTA file (the text before the first space in each `>` header line).

Example TSV (`new_proteins_meta.tsv`):
```
protein_id      phylum          species
prot_001        Chordata        XENTR
prot_002        Chordata        XENTR
prot_003        Arthropoda      DROME
```

Any additional columns in the metadata file will be automatically added to the database parquet. This is useful if you want to add extra annotations (e.g. genome source, assembly version) that do not exist in the current database — they will show up as new columns in all future search results.

> **Important:** The order of vectors in the FAISS index must exactly match the row order in the parquet file. Both scripts always append to the index and parquet simultaneously to guarantee this. Never edit one file without the other.

---

### `add_embeddings_to_database.py` — pre-computed embeddings (HDF5 input)

Use this when you already have ProtT5 embeddings stored in an HDF5 file (e.g. produced by bio-embeddings or FANTASIA) and want to add them directly without re-computing.

```
python add_embeddings_to_database.py --h5 <H5_FILE> --database <DIR> --dataset <NAME> [options]
```

#### Required arguments

| Argument | Description |
|----------|-------------|
| `--h5` | HDF5 file with pre-computed embeddings. Each key is a protein ID (or `prefix\|protein_id`); each value is a 1024-dim float vector. |
| `--database` / `-d` | NEBULA database directory. |
| `--dataset` | Label for this set of proteins (e.g. `GOA_uniprot_2025`). Stored in the `dataset` metadata column and usable with `--filter`. |

#### Optional arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--annotations` | — | GO annotation file (tab-separated: `protein_id TAB GO:XXXX,GO:YYYY`). GO terms are stored in a `go_terms` column in the metadata. |
| `--metadata` / `-m` | — | CSV or TSV with a `protein_id` column and extra metadata columns (phylum, taxonomy, …). |
| `--phylum` | — | Phylum applied to all proteins (optional, can leave empty for GOA datasets). |
| `--species` | — | Override species code. By default, species is parsed from the original_id (e.g. `GPI7_YEAST` → `YEAST`). |
| `--backup` | off | Timestamped backup of the database files before modifying. Strongly recommended. |
| `--skip-duplicates` | on | Skip proteins whose ID is already in the database. |
| `--batch-size` | 100000 | Vectors loaded and added per batch (tune for available RAM). |

> **RAM requirement:** Each dataset's FAISS index must be fully loaded into memory to add new vectors. For `metazoa_prot` (~23 M proteins) the index is ~88 GB. A new, small dataset starts with an empty index and only grows as you add vectors to it. Make sure the machine running this script has RAM ≥ the size of the target dataset's index. This script does **not** require a GPU.

#### HDF5 key formats accepted

```
# Plain protein ID:
"NTF2_RAT"

# Prefixed with a batch/part label (prefix is stripped automatically):
"parte1|00005843e88e0893bd94af9d22cbaa58"
```

#### Examples

The `GOA_uniprot_2025` dataset included in the NEBULA reference database was sourced from [FANTASIA-Lite](https://github.com/CBBIO/FANTASIA-Lite). It is built from the UniProt November 2025 release and includes only proteins with experimental GO evidence, ensuring high-quality functional annotations. Data was generated using PIS v3.1.0, the internal system used to extract and preprocess UniProt, PDB, and GOA data.

```bash
# Add GOA embeddings and attach GO annotations
python add_embeddings_to_database.py \
    --h5 lookup_table_GOA_uniprot_2025/concatenated_embeddings_unique_keys.h5 \
    --database database/ \
    --dataset GOA_uniprot_2025 \
    --annotations lookup_table_GOA_uniprot_2025/annotations_2025_HQ.txt \
    --backup

# Without GO annotations (protein_id, species, dataset only)
python add_embeddings_to_database.py \
    --h5 embeddings.h5 \
    --database database/ \
    --dataset GOA_uniprot_2025 \
    --backup

# With an additional metadata TSV for extra columns (phylum, taxonomy, etc.)
python add_embeddings_to_database.py \
    --h5 embeddings.h5 \
    --database database/ \
    --dataset GOA_uniprot_2025 \
    --annotations annotations.txt \
    --metadata extra_metadata.tsv \
    --backup
```

#### The `dataset` column and filtering

Each dataset's parquet contains a `dataset` column matching the `--dataset` label you provided. This lets you restrict any search to a specific dataset:

```bash
# Search only against GOA proteins
python nebula.py -q proteins.fasta -d database/ --filter "dataset == 'GOA_uniprot_2025'"

# Search only against the original eukaryotic genomes
python nebula.py -q proteins.fasta -d database/ --filter "dataset == 'metazoa_prot'"
```

When a filter targets a specific dataset, NEBULA skips loading the FAISS index for all other datasets — so only the matching dataset's index is ever loaded into RAM. To select whole datasets, `--datasets` is simpler and cheaper, because the metadata tables of the other datasets are not read either.

---

### `batch_add_species_dir.py` — bulk-add a directory of per-species HDF5 files

Use this when you have many pre-computed embedding files organized as one sub-folder per species — e.g. a directory of genome-wide embedding exports. Calling `add_embeddings_to_database.py` once per species would be impractical (it reloads and rewrites the full index from disk on every call); this script builds the index once, incrementally, and writes it a single time at the end.

```
python batch_add_species_dir.py --input-dir <DIR> --database <DIR> --dataset <NAME> [options]
```

Expected input structure:

```
input_dir/
├── Species_A/
│   ├── reduced_embeddings_file.h5   ← required — bio-embeddings format (original_id attribute)
│   └── *_GOs_merged.tsv             ← optional — GO annotations, format: protein_id<TAB>GO:XXXX, GO:YYYY
├── Species_B/
│   └── ...
└── ...
```

#### Required arguments

| Argument | Short | Description |
|----------|-------|-------------|
| `--input-dir` | `-i` | Directory containing one sub-folder per species, each with `reduced_embeddings_file.h5`. |
| `--database` | `-d` | NEBULA database directory. |
| `--dataset` | | Dataset label (e.g. `viridiplantae`). Used as the output filename stem (`{dataset}.index`, `{dataset}.parquet`) and stored in the metadata. |

#### Optional arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--batch-size` | `500000` | Number of vectors added to the FAISS index per batch. |
| `--skip-go` | off | Skip loading `*_GOs_merged.tsv` files even if present. |
| `--resume` | off | If `{dataset}.parquet` already exists, skip species already present and append the rest (a protein is skipped only if the same protein ID was already added for the same species or genome; the same ID in different species is kept). Requires reloading the existing index into RAM. |

Output metadata columns: `protein_id`, `species_folder`, `go_terms`, `dataset`. No phylum/taxonomy columns are added — if you don't have that metadata yet, add it later by joining a separate metadata table on `protein_id` or `species_folder`.

#### Example

```bash
python batch_add_species_dir.py \
    --input-dir /path/to/plant_embeddings/viridiplantae_species \
    --database database/ \
    --dataset viridiplantae

python batch_add_species_dir.py \
    --input-dir /path/to/plant_embeddings/non_viridi_species \
    --database database/ \
    --dataset non_viridiplantae
```

> **RAM requirement:** Since this builds a brand-new index incrementally, it does **not** need to load an existing huge index into RAM (unless `--resume` is used on an existing dataset). Memory usage scales with `--batch-size` and the number of proteins collected before each flush, not with the final index size.

---

### `split_database.py` — split a monolithic database into per-dataset files

If you have an existing monolithic NEBULA database (`global_flat.index` + `global_flat.parquet`) and want to migrate to the per-dataset architecture, use this script:

```bash
python split_database.py --database database/
```

It reads the `dataset` column in `global_flat.parquet`, extracts the corresponding vectors from `global_flat.index` for each dataset label, and writes `{dataset}.index` + `{dataset}.parquet` files. After verifying the output, delete the original files:

```bash
rm database/global_flat.index database/global_flat.parquet
```

Or pass `--delete-original` to do this automatically. Use `--dry-run` to preview what would be created without writing anything.

---

## Citation

If you use NEBULA in your research, please cite:

> NEBULA: navigating protein embedding space across the eukaryote tree of life.
>
> *pre-print at doi: https://doi.org/10.64898/2026.12.14.774072*

Belén Carbonetto<sup>1</sup>, Daniela Burnes<sup>1</sup>, Hafssa El Hany Milada<sup>1</sup>, Íñigo de Martín-Agirre<sup>2</sup>,  Emma Rion<sup>1</sup>, Ana Rojas<sup>3</sup>, Aureliano Bombarely<sup>2</sup> & Rosa Fernández<sup>1</sup>

<sup>1</sup> Metazoa Phylogenomics & Genome Evolution Lab, Institute of Evolutionary Biology (CSIC-UPF), Barcelona<br>
<sup>2</sup> Institute of Molecular and Cellular Plant Biology (CSIC-UV), Valencia<br>
<sup>3</sup> Andalusian Center for Developmental Biology (CSIC-UPO), Seville

---

## License

MIT License — see [LICENSE](LICENSE) for details.
