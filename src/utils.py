"""
Utility functions for NEBULA: FASTA parsing and misc helpers.
"""

from __future__ import annotations

import gzip
import re
import sys
from pathlib import Path
from typing import Iterator


def parse_fasta(fasta_path: str | Path) -> Iterator[tuple[str, str]]:
    """
    Parse a (multi)FASTA file and yield (header, sequence) pairs.
    Accepts plain FASTA or gzip-compressed FASTA (.gz / .gzip).

    The header is the full line after '>' (stripped).
    The sequence_id used downstream is everything up to the first whitespace.
    """
    fasta_path = Path(fasta_path)
    if not fasta_path.is_file():
        sys.exit(f"[ERROR] FASTA file not found: {fasta_path}")

    opener = gzip.open if fasta_path.suffix in {".gz", ".gzip"} else open

    header: str | None = None
    seq_chunks: list[str] = []

    with opener(fasta_path, "rt") as fh:
        for line in fh:
            line = line.rstrip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(seq_chunks)
                header = line[1:].strip()
                seq_chunks = []
            else:
                seq_chunks.append(line)

    if header is not None and seq_chunks:
        yield header, "".join(seq_chunks)


def sequence_id(header: str) -> str:
    """Return the sequence identifier (text before first whitespace)."""
    return header.split()[0]


def preprocess_sequence(seq: str) -> str:
    """
    Prepare a protein sequence for ProtT5 tokenization:
    - Uppercase
    - Replace ambiguous residues {U, Z, O, B} with 'X' (FANTASIA-Lite convention)
    - Add spaces between residues (required by ProtT5 tokenizer)
    """
    seq = seq.upper()
    seq = re.sub(r"[UZOB]", "X", seq)
    return " ".join(seq)
