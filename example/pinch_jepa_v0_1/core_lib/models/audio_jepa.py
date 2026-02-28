""" Joint-Embedding Predictive Architecture for Audio (inference only).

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
    from flash_attn import flash_attn_func, flash_attn_varlen_func
    from flash_attn.bert_padding import unpad_input, pad_input
    HAS_FLASH_ATTN = True
except ImportError:
    HAS_FLASH_ATTN = False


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
# Padding mask utilities
# ============================================================

def compute_valid_time_patches(
    wav_lengths: torch.Tensor,
    sample_rate: int,
    max_seconds: float,
    target_time_bins: int,
    patch_size_t: int,
) -> torch.Tensor:
    """Compute number of valid time patches per sample from waveform lengths.

    Args:
        wav_lengths: [B] waveform lengths in samples.
        sample_rate: Audio sample rate.
        max_seconds: Maximum clip length in seconds.
        target_time_bins: Number of mel spectrogram time bins.
        patch_size_t: Patch size in the time dimension.

    Returns:
        [B] tensor of valid time patch counts, each in [1, num_patches_t].
    """
    max_samples = int(sample_rate * max_seconds)
    num_patches_t = target_time_bins // patch_size_t

    valid_fraction = wav_lengths.float() / max_samples
    valid_time_bins = (valid_fraction * target_time_bins).long()
    # Ceiling division: how many patches cover the valid time bins
    valid_time_patches = (valid_time_bins + patch_size_t - 1) // patch_size_t
    valid_time_patches = valid_time_patches.clamp(min=1, max=num_patches_t)
    return valid_time_patches


def compute_patch_padding_mask(
    valid_time_patches: torch.Tensor,
    num_patches_t: int,
    num_patches_f: int,
) -> torch.Tensor:
    """Create [B, N] boolean mask: True=valid patch, False=padding.

    Patches are in row-major order: index = t * num_patches_f + f.
    All freq patches for a valid time position are valid; all freq patches
    for a padding time position are invalid.

    Args:
        valid_time_patches: [B] number of valid time patches per sample.
        num_patches_t: Total time patches (e.g. 32).
        num_patches_f: Total freq patches (e.g. 6).

    Returns:
        [B, N] boolean mask where N = num_patches_t * num_patches_f.
    """
    device = valid_time_patches.device
    # Time index for each patch: [N]
    time_indices = torch.arange(num_patches_t, device=device)
    time_indices = time_indices.unsqueeze(1).expand(-1, num_patches_f).reshape(-1)

    # Compare: patch is valid if its time index < valid_time_patches[b]
    mask = time_indices.unsqueeze(0) < valid_time_patches.unsqueeze(1)  # [B, N]
    return mask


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

    def forward(self, waveform: torch.Tensor, wav_lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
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
            if wav_lengths is not None:
                valid_len = wav_lengths[i].item()
                wav_i = waveform[i, :valid_len].unsqueeze(0).cpu()
            else:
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
    """Multi-head self-attention with padding-aware FlashAttention (cu_seqlens) and SDPA fallback."""

    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = False,
                 attn_drop: float = 0.0, proj_drop: float = 0.0,
                 use_flash_attn: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.use_flash_attn = use_flash_attn and HAS_FLASH_ATTN
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: [B, N, C] input tensor.
            key_padding_mask: [B, N] bool, True=valid, False=padding. None=all valid.
        """
        B, N, C = x.shape

        if self.use_flash_attn:
            return self._forward_flash(x, key_padding_mask)
        else:
            return self._forward_sdpa(x, key_padding_mask)

    def _forward_flash(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """FlashAttention path using flash_attn_varlen_func with cu_seqlens."""
        B, N, C = x.shape
        qkv = self.qkv(x)  # [B, N, 3*C]

        if key_padding_mask is not None and not key_padding_mask.all():
            # Variable-length path via cu_seqlens
            qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim)
            # unpad_input expects [B, N, ...] and mask [B, N] (1=valid, 0=pad)
            qkv_unpad, indices, cu_seqlens, max_seqlen, _ = unpad_input(
                qkv, key_padding_mask.to(torch.int32)
            )
            # qkv_unpad: [total_valid, 3, num_heads, head_dim]
            q, k, v = qkv_unpad.unbind(dim=1)

            out_unpad = flash_attn_varlen_func(
                q, k, v,
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_k=cu_seqlens,
                max_seqlen_q=max_seqlen,
                max_seqlen_k=max_seqlen,
                dropout_p=self.attn_drop if self.training else 0.0,
            )
            # out_unpad: [total_valid, num_heads, head_dim]
            x = pad_input(out_unpad, indices, B, N)  # [B, N, num_heads, head_dim]
            x = x.reshape(B, N, C)
        else:
            # No padding — use efficient flash_attn_func directly
            qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim)
            x = flash_attn_func(
                qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2],
                dropout_p=self.attn_drop if self.training else 0.0,
            )
            x = x.reshape(B, N, C)

        x = self.proj(x)
        x = self.proj_drop(x)
        return x

    def _forward_sdpa(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """SDPA fallback path with additive attention mask."""
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        attn_mask = None
        if key_padding_mask is not None and not key_padding_mask.all():
            # Convert bool mask [B, N] to additive mask [B, 1, 1, N]
            attn_mask = torch.zeros(B, 1, 1, N, device=x.device, dtype=q.dtype)
            attn_mask.masked_fill_(~key_padding_mask.unsqueeze(1).unsqueeze(1), float('-inf'))

        x = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.attn_drop if self.training else 0.0,
        )
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    """ViT transformer block with pre-norm and padding-aware attention."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0,
                 qkv_bias: bool = False, drop: float = 0.0, attn_drop: float = 0.0,
                 drop_path: float = 0.0, act_layer=nn.GELU, norm_layer=nn.LayerNorm,
                 use_flash_attn: bool = True):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads, qkv_bias, attn_drop, drop,
                              use_flash_attn=use_flash_attn)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        y = self.attn(self.norm1(x), key_padding_mask=key_padding_mask)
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
    """ViT encoder for Audio-JEPA with padding-aware attention and optional EOS token."""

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
        use_eos_token: bool = True,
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
        self.num_patches_h = self.patch_embed.num_patches_h
        self.num_patches_w = self.patch_embed.num_patches_w

        # Fixed 2D sincos positional embedding
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim), requires_grad=False)
        pos_embed = get_2d_sincos_pos_embed(
            embed_dim, self.patch_embed.num_patches_h, self.patch_embed.num_patches_w, cls_token=False
        )
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Learned <|endofspeech|> token
        self.use_eos_token = use_eos_token
        if use_eos_token:
            self.eos_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            trunc_normal_(self.eos_token, std=init_std)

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

    def _insert_eos(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor,
        valid_time_patches: torch.Tensor,
    ) -> torch.Tensor:
        """Replace first padding time-column with EOS token embeddings.

        For each sample with padding, the 6 frequency patches at time position
        valid_time_patches[b] are replaced with the learned EOS embedding, and
        their padding_mask positions are flipped to True.

        Args:
            x: [B, N, D] patch embeddings (after pos_embed).
            padding_mask: [B, N] bool mask (modified in-place).
            valid_time_patches: [B] valid time patch counts.

        Returns:
            x: [B, N, D] with EOS inserted.
        """
        B = x.shape[0]
        num_patches_f = self.num_patches_w
        num_patches_t = self.num_patches_h

        has_padding = valid_time_patches < num_patches_t  # [B]
        if not has_padding.any():
            return x

        # For samples with padding, compute the patch indices at the EOS time column
        # Patch index = t * num_patches_f + f, for f in [0, num_patches_f)
        eos_time = valid_time_patches.clamp(max=num_patches_t - 1)  # [B]
        freq_offsets = torch.arange(num_patches_f, device=x.device)  # [num_patches_f]
        eos_indices = eos_time.unsqueeze(1) * num_patches_f + freq_offsets.unsqueeze(0)  # [B, num_patches_f]

        # Replace embeddings at EOS positions with the learned EOS token
        eos_embed = self.eos_token.expand(B, num_patches_f, -1)  # [B, num_patches_f, D]
        # Only apply to samples that actually have padding
        mask_expand = has_padding.unsqueeze(1).unsqueeze(2)  # [B, 1, 1]
        eos_embed = eos_embed * mask_expand.float()

        # Scatter the EOS embeddings into x
        idx_expand = eos_indices.unsqueeze(-1).expand(-1, -1, x.shape[-1])  # [B, num_patches_f, D]
        # Zero out existing values at EOS positions for samples with padding, then add EOS
        # Use a mask to selectively replace
        for b in range(B):
            if has_padding[b]:
                x[b].scatter_(0, idx_expand[b], eos_embed[b])
                padding_mask[b].scatter_(0, eos_indices[b], torch.ones(num_patches_f, dtype=torch.bool, device=x.device))

        return x

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        valid_time_patches: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, 1, H, W] mel spectrogram.
            padding_mask: [B, N] bool, True=valid, False=padding. None=all valid.
            valid_time_patches: [B] valid time patch counts (needed for EOS insertion).

        Returns:
            [B, N, D] patch embeddings.
        """
        x = self.patch_embed(x)  # [B, N, D]
        x = x + self.pos_embed

        # Insert EOS token at the boundary between valid and padding patches
        if self.use_eos_token and padding_mask is not None and valid_time_patches is not None:
            x = self._insert_eos(x, padding_mask, valid_time_patches)

        # Optimization: skip masking if all patches are valid
        kpm = None
        if padding_mask is not None and not padding_mask.all():
            kpm = padding_mask

        for blk in self.blocks:
            x = blk(x, key_padding_mask=kpm)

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
        drop_path_rate: float = 0.0,
        qkv_bias: bool = True,
        f_min: int = 20,
        use_flash_attn: bool = True,
        use_eos_token: bool = True,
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

        # Context encoder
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
            use_eos_token=use_eos_token,
        )

    def _compute_padding_info(self, wav_lengths: torch.Tensor):
        """Compute padding mask and valid time patches from waveform lengths.

        Returns:
            padding_mask: [B, N] bool (True=valid)
            valid_time_patches: [B] int
        """
        valid_time_patches = compute_valid_time_patches(
            wav_lengths, self.sample_rate, self.max_seconds,
            self.target_time_bins, self.patch_size[0],
        )
        padding_mask = compute_patch_padding_mask(
            valid_time_patches, self.num_patches_h, self.num_patches_w,
        )
        return padding_mask, valid_time_patches

    def waveform_to_spectrogram(self, wav: torch.Tensor, wav_lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Convert waveform [B, T] to mel spectrogram [B, 1, H, W]."""
        return self.mel_spec(wav, wav_lengths)

    def encode(self, wav: torch.Tensor, wav_lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Inference: wav [B, T] -> patch embeddings [B, N, D]."""
        spec = self.waveform_to_spectrogram(wav, wav_lengths)

        padding_mask = None
        valid_time_patches = None
        if wav_lengths is not None:
            padding_mask, valid_time_patches = self._compute_padding_info(wav_lengths)

        return self.encoder(spec, padding_mask=padding_mask, valid_time_patches=valid_time_patches)
