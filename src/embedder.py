"""
ProtT5 embedding generation for NEBULA.

The embedding approach used here (model loading, preprocessing, and mean pooling)
follows the implementation in FANTASIA-Lite:
  https://github.com/CBBIO/FANTASIA-Lite

FANTASIA-Lite main developers:
  Ana M. Rojas         — a.rojas.m@csic.es
  Àlex Domínguez Rodríguez — adomrod4@upo.es

Model: Rostlab/prot_t5_xl_uniref50 (full encoder-decoder; encoder extracted at runtime)
Pooling: mean over all token positions including EOS (FANTASIA-Lite convention)
Output: 1024-dimensional float32 vector per protein
"""

from __future__ import annotations

import gc
import sys

import numpy as np
import torch


def load_model(device: str = "cpu"):
    """
    Download (first run) and load the ProtT5 model + tokenizer.

    Parameters
    ----------
    device : str
        "cpu", "cuda", or "cuda:N" for a specific GPU.

    Returns
    -------
    tokenizer, model, device_obj
    """
    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError:
        sys.exit(
            "[ERROR] 'transformers' package not found. "
            "Install it with: pip install transformers sentencepiece"
        )

    model_name = "Rostlab/prot_t5_xl_uniref50"
    print(f"[INFO] Loading ProtT5 model '{model_name}' …", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    model     = AutoModel.from_pretrained(model_name)

    device_obj = torch.device(device)

    if device_obj.type == "cpu":
        model = model.float()
    else:
        model = model.half()

    model = model.to(device_obj).eval()
    print(f"[INFO] Model loaded on {device_obj}.", flush=True)
    return tokenizer, model, device_obj


def embed_sequences(
    seq_ids: list[str],
    sequences: list[str],
    tokenizer,
    model,
    device: torch.device,
    batch_size: int = 4,
    max_batch_residues: int | None = None,
) -> dict[str, np.ndarray]:
    """
    Compute mean-pooled ProtT5 embeddings for a list of protein sequences.

    Follows FANTASIA-Lite's embedding approach: the encoder of the full
    Rostlab/prot_t5_xl_uniref50 model is used for the forward pass, and
    mean pooling is computed over all token positions including EOS.

    Sequences are sorted by length before batching so similar-length sequences
    are grouped together. This minimises padding waste and prevents one long
    sequence from inflating memory usage for the rest of its batch. A residue
    budget (max_batch_residues) further limits each batch so that very long
    sequences are automatically processed in smaller groups or alone.

    Parameters
    ----------
    seq_ids : list[str]
        Protein identifiers (one per sequence).
    sequences : list[str]
        Raw protein sequences (single-letter amino acid code).
    tokenizer : AutoTokenizer
    model : AutoModel
    device : torch.device
    batch_size : int
        Maximum number of sequences per forward pass.
    max_batch_residues : int or None
        Maximum padded residues per batch (max_len_in_batch × n_in_batch).
        Defaults to batch_size × 1500.

    Returns
    -------
    dict mapping seq_id → 1D numpy array of shape (1024,)
    """
    from src.utils import preprocess_sequence

    if max_batch_residues is None:
        max_batch_residues = batch_size * 1000

    n = len(seq_ids)

    # Sort by ascending length so similar-length sequences land in the same batch.
    order = sorted(range(n), key=lambda i: len(sequences[i]))
    sorted_ids  = [seq_ids[i]   for i in order]
    sorted_seqs = [sequences[i] for i in order]

    # Build batches respecting both batch_size and the residue budget.
    batches: list[tuple[list[str], list[str]]] = []
    b_ids:   list[str] = []
    b_seqs:  list[str] = []
    cur_max = 0

    for sid, seq in zip(sorted_ids, sorted_seqs):
        projected = max(cur_max, len(seq)) * (len(b_ids) + 1)
        if b_ids and (len(b_ids) >= batch_size or projected > max_batch_residues):
            batches.append((b_ids, b_seqs))
            b_ids, b_seqs, cur_max = [], [], 0
        b_ids.append(sid)
        b_seqs.append(seq)
        cur_max = max(cur_max, len(seq))

    if b_ids:
        batches.append((b_ids, b_seqs))

    embeddings: dict[str, np.ndarray] = {}
    done = 0

    for b_ids, b_seqs in batches:
        done += len(b_ids)
        print(f"[INFO] Embedding sequences {done - len(b_ids) + 1}–{done} / {n} …", flush=True)

        preprocessed = [preprocess_sequence(s) for s in b_seqs]

        inputs = tokenizer(
            preprocessed,
            add_special_tokens=True,
            padding="longest",
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            if getattr(model.config, "is_encoder_decoder", False) and hasattr(model, "encoder"):
                outputs = model.encoder(**inputs)
            else:
                outputs = model(**inputs)

        # last_hidden_state: (batch, seq_len, 1024)
        # Pool over all token positions including EOS (FANTASIA-Lite convention).
        hidden = outputs.last_hidden_state.float()
        mask   = inputs["attention_mask"].float().unsqueeze(-1)   # (batch, seq_len, 1)
        mean_emb = ((hidden * mask).sum(dim=1) / mask.sum(dim=1)).cpu().numpy()

        for seq_id, emb in zip(b_ids, mean_emb):
            embeddings[seq_id] = emb.astype(np.float32)

        # Explicitly free all GPU tensors from this batch before the next one.
        # The full Rostlab/prot_t5_xl_uniref50 model (encoder + decoder) uses
        # ~6 GB VRAM in fp16, so headroom for computation is limited. Without
        # explicit deletion, intermediate tensors accumulate and cause OOM.
        del outputs, hidden, mask, inputs
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return embeddings
