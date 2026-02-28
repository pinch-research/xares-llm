"""Finite Scalar Quantization (FSQ)."""

import math
from typing import List, Tuple
import torch
import torch.nn as nn


class FiniteScalarQuantizer(nn.Module):
    """
    Finite Scalar Quantizer with deterministic quantization.

    No codebook learning, no commitment loss. Quantizes each dimension
    independently to fixed scalar levels.
    """

    def __init__(self,
                 levels: List[int],
                 dim: int,
                 normalized: bool = True,
                 use_tanh: bool = True,
                 temperature: float = 1.0):
        super().__init__()
        assert dim % len(levels) == 0
        self.levels = levels
        self.dim = dim
        self.normalized = normalized
        self.use_tanh = use_tanh
        self.temperature = temperature
        self.dims_per_level = dim // len(levels)
        self.boundaries = nn.ModuleList()
        for L in levels:
            if normalized:
                bounds = torch.linspace(-1 + 1/L, 1 - 1/L, L)
            else:
                bounds = torch.linspace(1/(2*L), 1 - 1/(2*L), L)
            mod = nn.Module()
            mod.register_buffer('bounds', bounds)
            self.boundaries.append(mod)
        self.implicit_codebook_size = math.prod(levels)

    def quantize(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, D, T = z.shape
        assert D == self.dim
        z = z.permute(0,2,1).contiguous()
        z_flat = z.view(-1, D)
        if self.use_tanh:
            z_flat = torch.tanh(z_flat / self.temperature) * self.temperature
        z_q_list, indices_list = [], []
        for i, L in enumerate(self.levels):
            s = i * self.dims_per_level
            e = s + self.dims_per_level
            z_group = z_flat[:, s:e]
            bounds = self.boundaries[i].bounds
            dist = (z_group.unsqueeze(-1) - bounds.view(1,1,L)).abs()
            idx = torch.argmin(dist, dim=-1)
            z_q_group = bounds[idx]
            z_q_list.append(z_q_group)
            indices_list.append(idx)
        z_q_flat = torch.cat(z_q_list, dim=1)
        all_idx = torch.cat(indices_list, dim=1)
        z_q = z_q_flat.view(B, -1, D).permute(0,2,1).contiguous()
        return z_q, all_idx.view(B, -1, D)

    def forward(self, z_e: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass with straight-through estimator.

        Args:
            z_e: Pre-quantization latent features [B, D, T]

        Returns:
            z_q: Quantized features [B, D, T] (with gradients to z_e via STE)
            indices: Quantization indices [B, T, D]
            aux_loss: Auxiliary loss (always 0 for FSQ)
        """
        z_q, indices = self.quantize(z_e)
        # Straight-through estimator: forward uses z_q, backward uses z_e
        z_q = z_e + (z_q - z_e).detach()
        aux_loss = torch.tensor(0.0, device=z_e.device, dtype=z_e.dtype)
        return z_q, indices, aux_loss
