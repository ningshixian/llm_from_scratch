"""
Shared runtime, seeding, padding, and evaluation helpers used across all training stages.
"""

from __future__ import annotations

import random
from typing import Sequence

import numpy as np
import torch


def resolve_device(requested: str = "auto") -> str:
    """Resolve 'auto' into cuda -> mps -> cpu, or return explicit device string."""
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pad_sequences(
    seqs: Sequence[Sequence[int]],
    pad_id: int,
    device: str,
    masks: Sequence[Sequence[int]] | None = None,
    max_len: int | None = None,
    left_pad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Pad variable-length token sequences into dense tensors on `device`.
    Returns:
        tokens:  (B, L) long
        mask:    (B, L) bool (True on provided mask==1, or non-pad tokens if masks is None)
        lengths: (B,) long true sequence lengths (after truncation to max_len)
    """
    if not seqs:
        raise ValueError("Cannot pad empty sequence list")
    target_len = max(len(s) for s in seqs)
    if max_len is not None:
        target_len = min(target_len, max_len)
    target_len = max(target_len, 1)

    B = len(seqs)
    x = torch.full((B, target_len), pad_id, dtype=torch.long, device=device)
    m = torch.zeros((B, target_len), dtype=torch.bool, device=device)
    lengths = torch.zeros(B, dtype=torch.long, device=device)

    for i, s in enumerate(seqs):
        L = min(len(s), target_len)
        lengths[i] = L
        if L == 0:
            continue
        start = target_len - L if left_pad else 0
        x[i, start : start + L] = torch.tensor(s[:L], dtype=torch.long, device=device)
        if masks is not None:
            m[i, start : start + L] = torch.tensor(masks[i][:L], dtype=torch.bool, device=device)
        else:
            m[i, start : start + L] = True
    return x, m, lengths
