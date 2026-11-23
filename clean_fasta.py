#!/usr/bin/env python3
"""
clean_fasta.py — remove stop-codon symbols (*) from a protein FASTA before running NEBULA.

Why: ProtT5 does not know the symbol '*'; its tokenizer turns it into an unknown token, which
changes the embedding (cosine similarity with the embedding of the same sequence without '*'
drops to ~0.995). The reference database was built from sequences without '*'.

Usage:
    python clean_fasta.py --input proteins.faa --output proteins_clean.faa
    python clean_fasta.py -i proteins.faa.gz -o proteins_clean.faa      # gzip input is read directly

Behaviour:
  * headers (lines starting with '>') are copied unchanged;
  * every '*' is deleted from the sequence lines (a '*' inside a sequence is deleted too, so the
    residues on both sides are joined; a warning counts these cases);
  * records that are empty after cleaning are dropped (and counted);
  * a summary is printed to stderr.
"""
import argparse
import gzip
import sys


def open_in(path):
    if path == "-":
        return sys.stdin
    return gzip.open(path, "rt") if path.endswith((".gz", ".gzip")) else open(path)


def main():
    ap = argparse.ArgumentParser(description="Remove '*' (stop codons) from a protein FASTA file.")
    ap.add_argument("-i", "--input", required=True, help="Input FASTA ('-' for stdin; .gz accepted).")
    ap.add_argument("-o", "--output", required=True, help="Output FASTA ('-' for stdout).")
    a = ap.parse_args()

    out = sys.stdout if a.output == "-" else open(a.output, "w")
    n_rec = n_star_rec = n_internal = n_dropped = 0
    header, seq_lines = None, []

    def flush():
        nonlocal n_rec, n_star_rec, n_internal, n_dropped
        if header is None:
            return
        n_rec += 1
        raw = "".join(l.strip() for l in seq_lines)
        if "*" in raw:
            n_star_rec += 1
            if "*" in raw.rstrip("*"):
                n_internal += 1
        clean = [l.replace("*", "") for l in seq_lines]
        if not "".join(l.strip() for l in clean):
            n_dropped += 1
            print(f"WARNING: record '{header[1:].split()[0]}' is empty after removing '*' and was dropped.", file=sys.stderr)
            return
        out.write(header + "\n")
        for l in clean:
            if l.strip():
                out.write(l + "\n")

    with open_in(a.input) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith(">"):
                flush()
                header, seq_lines = line, []
            elif header is not None:
                seq_lines.append(line)
        flush()
    if out is not sys.stdout:
        out.close()
    print(f"[clean_fasta] {n_rec} records read; {n_star_rec} contained '*' "
          f"({n_internal} with '*' inside the sequence); {n_dropped} dropped; "
          f"{n_rec - n_dropped} written.", file=sys.stderr)


if __name__ == "__main__":
    main()
