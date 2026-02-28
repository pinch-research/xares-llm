"""Joint-Embedding Predictive Architecture for Audio.

ViT backbone operating on mel spectrogram patches for self-supervised
audio representation learning. Based on the I-JEPA paradigm adapted for audio.

Reference: Audio-JEPA (https://github.com/Audio-JEPA)
"""

import math
from functools import partial
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.compliance.kaldi as kaldi

try:
    from flash_attn.modules.mha import MHA
    HAS_FLASH_ATTN = True
except ImportError:
    HAS_FLASH_ATTN = False


# ============================================================
# Utility functions
# ============================================================

def _no_grad_trunc_normal_(tensor, mean, std, a, b):
    """Truncated normal initialization (from timm)."""
    def norm_cdf(x):
        return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

    with torch.no_grad():
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)
        tensor.uniform_(2 * l - 1, 2 * u - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.0))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor


def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)


# ============================================================
# Positional embeddings (2D sincos, from I-JEPA reference)
# ============================================================

def get_2d_sincos_pos_embed(embed_dim: int, grid_size_h: int, grid_size_w: int, cls_token: bool = False):
    """Generate 2D sincos positional embeddings.

    Returns:
        pos_embed: [grid_size_h * grid_size_w, embed_dim]
    """
    grid_h = np.arange(grid_size_h, dtype=float)
    grid_w = np.arange(grid_size_w, dtype=float)
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0)
    grid = grid.reshape([2, 1, grid_size_h, grid_size_w])
    pos_embed = _get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed


def _get_2d_sincos_pos_embed_from_grid(embed_dim: int, grid):
    assert embed_dim % 2 == 0
    emb_h = _get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = _get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    return np.concatenate([emb_h, emb_w], axis=1)


def _get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos):
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=float)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega

    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)

    emb_sin = np.sin(out)
    emb_cos = np.cos(out)
    return np.concatenate([emb_sin, emb_cos], axis=1)


# ============================================================
# Mel spectrogram transform
# ============================================================

class MelSpecTransform(nn.Module):
    """On-the-fly mel spectrogram computation using Kaldi fbank.

    Converts raw waveform to log-mel spectrogram suitable for patch embedding.
    Output shape: [B, 1, target_time_bins, n_mels].
    """

    def __init__(
        self,
        sr: int = 16000,
        n_mels: int = 96,
        target_time_bins: int = 512,
        clip_length_s: float = 10.0,
        f_min: int = 20,
        f_max: Optional[int] = None,
    ):
        super().__init__()
        self.sr = sr
        self.n_mels = n_mels
        self.target_time_bins = target_time_bins
        self.clip_length_s = clip_length_s
        self.f_min = f_min
        self.f_max = f_max if f_max is not None else sr // 2

        # Auto-compute hop and frame lengths (in ms) to hit target_time_bins
        self.hop_length_ms = (clip_length_s * 1000) / target_time_bins
        self.frame_length_ms = 2.5 * self.hop_length_ms

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveform: [B, T] raw audio at self.sr

        Returns:
            spec: [B, 1, target_time_bins, n_mels]
        """
        device = waveform.device
        B = waveform.shape[0]
        specs = []

        for i in range(B):
            wav_i = waveform[i].unsqueeze(0).cpu()  # kaldi.fbank requires CPU [1, T]
            spec_i = kaldi.fbank(
                wav_i - wav_i.mean(),
                sample_frequency=self.sr,
                frame_length=self.frame_length_ms,
                frame_shift=self.hop_length_ms,
                num_mel_bins=self.n_mels,
                high_freq=self.f_max,
                low_freq=self.f_min,
                use_log_fbank=True,
                window_type="hanning",
            )  # [T_bins, n_mels]

            # Pad or truncate to target_time_bins
            if spec_i.shape[0] < self.target_time_bins:
                pad = self.target_time_bins - spec_i.shape[0]
                spec_i = torch.cat([spec_i, torch.zeros(pad, self.n_mels)], dim=0)
            elif spec_i.shape[0] > self.target_time_bins:
                spec_i = spec_i[: self.target_time_bins]

            specs.append(spec_i)

        # Stack and add channel dim: [B, target_time_bins, n_mels] -> [B, 1, H, W]
        specs = torch.stack(specs, dim=0).to(device)
        return specs.unsqueeze(1)


# ============================================================
# ViT building blocks
# ============================================================

def drop_path(x: torch.Tensor, drop_prob: float = 0.0, training: bool = False) -> torch.Tensor:
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    """Stochastic depth per sample."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return drop_path(x, self.drop_prob, self.training)


class MLP(nn.Module):
    """Standard 2-layer MLP with GELU activation."""

    def __init__(self, in_features: int, hidden_features: Optional[int] = None,
                 out_features: Optional[int] = None, act_layer=nn.GELU, drop: float = 0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    """Standard multi-head self-attention (fallback when flash_attn unavailable)."""

    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = False,
                 attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        x = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_drop if self.training else 0.0,
        )
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    """ViT transformer block with pre-norm."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0,
                 qkv_bias: bool = False, drop: float = 0.0, attn_drop: float = 0.0,
                 drop_path: float = 0.0, act_layer=nn.GELU, norm_layer=nn.LayerNorm,
                 use_flash_attn: bool = True):
        super().__init__()
        self.norm1 = norm_layer(dim)

        if use_flash_attn and HAS_FLASH_ATTN:
            self.attn = MHA(
                embed_dim=dim,
                num_heads=num_heads,
                dropout=attn_drop,
                qkv_proj_bias=qkv_bias,
                use_flash_attn=True,
            )
        else:
            self.attn = Attention(dim, num_heads, qkv_bias, attn_drop, drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.attn(self.norm1(x))
        x = x + self.drop_path(y)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


# ============================================================
# Patch embedding
# ============================================================

class PatchEmbed(nn.Module):
    """2D patch embedding via Conv2d."""

    def __init__(self, input_size: Tuple[int, int] = (512, 96),
                 patch_size: Tuple[int, int] = (16, 16),
                 in_chans: int = 1, embed_dim: int = 768):
        super().__init__()
        self.input_size = input_size
        self.patch_size = patch_size
        self.num_patches_h = input_size[0] // patch_size[0]
        self.num_patches_w = input_size[1] // patch_size[1]
        self.num_patches = self.num_patches_h * self.num_patches_w

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, H, W]
        Returns:
            [B, num_patches, embed_dim]
        """
        return self.proj(x).flatten(2).transpose(1, 2)


# ============================================================
# Vision Transformer (encoder)
# ============================================================

class VisionTransformer(nn.Module):
    """ViT encoder for Audio-JEPA."""

    def __init__(
        self,
        input_size: Tuple[int, int] = (512, 96),
        patch_size: Tuple[int, int] = (16, 16),
        in_chans: int = 1,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        norm_layer=nn.LayerNorm,
        init_std: float = 0.02,
        use_flash_attn: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads

        if isinstance(input_size, int):
            input_size = (input_size, input_size)
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)

        self.patch_size = patch_size
        self.patch_embed = PatchEmbed(input_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches

        # Fixed 2D sincos positional embedding
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim), requires_grad=False)
        pos_embed = get_2d_sincos_pos_embed(
            embed_dim, self.patch_embed.num_patches_h, self.patch_embed.num_patches_w, cls_token=False
        )
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[i],
                    norm_layer=norm_layer,
                    use_flash_attn=use_flash_attn,
                )
                for i in range(depth)
            ]
        )
        self.norm = norm_layer(embed_dim)

        self.init_std = init_std
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, 1, H, W] mel spectrogram

        Returns:
            [B, N, D] patch embeddings
        """
        x = self.patch_embed(x)  # [B, N, D]
        x = x + self.pos_embed

        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x)
        return x


# ============================================================
# AudioJEPA: top-level model (inference only)
# ============================================================

class AudioJEPA(nn.Module):

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 96,
        target_time_bins: int = 512,
        max_seconds: float = 10.0,
        patch_size: Tuple[int, int] = (16, 16),
        embed_dim: int = 768,
        encoder_depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        drop_path_rate: float = 0.1,
        qkv_bias: bool = True,
        f_min: int = 20,
        use_flash_attn: bool = True,
        **kwargs,
    ):
        super().__init__()

        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.target_time_bins = target_time_bins
        self.max_seconds = max_seconds
        self.embed_dim = embed_dim

        input_size = (target_time_bins, n_mels)  # (512, 96)
        self.patch_size = patch_size
        self.num_patches_h = input_size[0] // patch_size[0]
        self.num_patches_w = input_size[1] // patch_size[1]
        self.num_patches = self.num_patches_h * self.num_patches_w

        norm_layer = partial(nn.LayerNorm, eps=1e-6)

        # Mel spectrogram transform
        self.mel_spec = MelSpecTransform(
            sr=sample_rate,
            n_mels=n_mels,
            target_time_bins=target_time_bins,
            clip_length_s=max_seconds,
            f_min=f_min,
        )

        # Encoder
        self.encoder = VisionTransformer(
            input_size=input_size,
            patch_size=patch_size,
            in_chans=1,
            embed_dim=embed_dim,
            depth=encoder_depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            drop_path_rate=drop_path_rate,
            norm_layer=norm_layer,
            use_flash_attn=use_flash_attn,
        )

    def waveform_to_spectrogram(self, wav: torch.Tensor) -> torch.Tensor:
        """Convert waveform [B, T] to mel spectrogram [B, 1, H, W]."""
        return self.mel_spec(wav)

    def encode(self, wav: torch.Tensor) -> torch.Tensor:
        """Encode wav [B, T] -> patch embeddings [B, N, D]."""
        spec = self.waveform_to_spectrogram(wav)
        return self.encoder(spec)
