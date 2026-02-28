"""Finite Scalar Quantization (FSQ) utility functions."""

from typing import List
import numpy as np
import torch


@torch.no_grad()
def _fsq_dim_radices(D: int, levels: List[int], device=None) -> torch.Tensor:
    """
    Compute FSQ radix per dimension.

    Args:
        D: Total number of dimensions
        levels: List of quantization levels per group
        device: Target device for tensor

    Returns:
        Tensor of radix values per dimension
    """
    assert D % len(levels) == 0, f"D={D} must be divisible by len(levels)={len(levels)}"
    per = D // len(levels)
    r = []
    for L in levels:
        r += [int(L)] * per
    return torch.tensor(r, dtype=torch.long, device=device)


@torch.no_grad()
def fsq_pack_indices(indices: torch.Tensor, levels: List[int], group_size: int = 7) -> torch.Tensor:
    """
    Pack FSQ indices into mixed-radix tokens.

    Args:
        indices: FSQ indices tensor of shape [B, T, D]
        levels: List of quantization levels
        group_size: Number of indices per token group

    Returns:
        Packed tokens of shape [B, T, G] where G = ceil(D / group_size)
    """
    B, T, D = indices.shape
    device = indices.device
    rad = _fsq_dim_radices(D, levels, device=device)
    G = (D + group_size - 1) // group_size

    pad = G * group_size - D
    if pad > 0:
        indices = torch.cat([indices, torch.zeros(B, T, pad, dtype=indices.dtype, device=device)], dim=2)
        rad = torch.cat([rad, torch.ones(pad, dtype=rad.dtype, device=device)], dim=0)

    toks = torch.zeros(B, T, 0, dtype=torch.long, device=device)
    for g in range(G):
        s, e = g * group_size, (g + 1) * group_size
        chunk = indices[:, :, s:e].long()
        rchunk = rad[s:e].long()
        tok = torch.zeros(B, T, dtype=torch.long, device=device)
        for k in range(rchunk.numel() - 1, -1, -1):
            tok = chunk[:, :, k] + tok * rchunk[k]
        toks = torch.cat([toks, tok.unsqueeze(-1)], dim=-1)
    return toks


@torch.no_grad()
def fsq_token_stats_from_indices(
    indices: torch.Tensor,
    fsq_levels: List[int],
    code_dim: int,
    sample_rate: int,
    strides: List[int],
    group_size: int = 7
) -> dict:
    """
    Compute token statistics from FSQ indices.

    Args:
        indices: FSQ indices tensor [B, T, D]
        fsq_levels: List of FSQ quantization levels
        code_dim: Latent code dimension
        sample_rate: Audio sample rate
        strides: List of downsampling strides
        group_size: Token group size

    Returns:
        Dictionary with token statistics (B, T, G, fps, seconds, tokens_total, tokens_per_sec, etc.)
    """
    hop = int(np.prod(strides))
    fps = float(sample_rate) / float(hop)
    packed = fsq_pack_indices(indices, levels=fsq_levels, group_size=group_size)
    B, T, G = packed.shape
    tokens_total = int(T) * int(G)
    tokens_per_sec = fps * float(G)
    seconds = float(T) / fps if fps > 0.0 else float("inf")
    return {
        "B": int(B), "T": int(T), "G": int(G), "fps": float(fps),
        "seconds": float(seconds), "tokens_total": int(tokens_total),
        "tokens_per_sec": float(tokens_per_sec), "group_size": int(group_size),
        "code_dim": int(code_dim), "hop": int(hop),
    }
