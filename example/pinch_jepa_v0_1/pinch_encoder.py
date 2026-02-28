"""PinchEncoder wrapper for XARES-LLM evaluation.

Wraps the Audio-JEPA ViT encoder and provides the interface expected by XARES-LLM:
- sampling_rate: 16000 Hz
- output_dim: embed_dim (768)
- hop_size_in_ms: time span per output frame (~312.5ms for 10s clips)
- forward(audio: [B, T]) -> ([B, T', D], [B, T'] or None)

Output: ViT patch embeddings averaged over the frequency dimension,
yielding one embedding per time-patch. When FSQ is enabled, outputs
are quantized bin indices (cast to float) instead of continuous embeddings.
"""

from typing import List, Optional

import torch
import torch.nn as nn
from loguru import logger
from huggingface_hub import hf_hub_download

from .core_lib.models.audio_jepa import AudioJEPA
from .core_lib.models.quantizer import FiniteScalarQuantizer

_HF_REPO_ID = "Pinch-Research/pinch-jepa"
_HF_FILENAME = "pinch_jepa_v0.1.pt"


class PinchEncoder(nn.Module):
    """Encoder wrapper for XARES-LLM evaluation."""

    def __init__(self, fsq_levels: Optional[List[int]] = None):
        super().__init__()

        # Architecture parameters (must match training config)
        self._embed_dim = 768
        self._n_mels = 96
        self._target_time_bins = 512
        self._patch_size = (16, 16)
        self._max_seconds = 10.0

        # Derived patch grid dimensions
        self._num_patches_t = self._target_time_bins // self._patch_size[0]  # 32
        self._num_patches_f = self._n_mels // self._patch_size[1]  # 6

        # External interface for XARES-LLM
        self.sampling_rate = 16000
        self.output_dim = self._embed_dim  # 768

        # hop_size_in_ms: each time-patch spans patch_size_t time bins
        # time_per_bin = max_seconds * 1000 / target_time_bins
        # hop = time_per_bin * patch_size_t
        time_per_bin_ms = (self._max_seconds * 1000) / self._target_time_bins
        self.hop_size_in_ms = time_per_bin_ms * self._patch_size[0]

        # Minimum samples needed for the fbank window in MelSpecTransform
        frame_length_ms = 2.5 * time_per_bin_ms
        self._min_input_samples = int(frame_length_ms * self.sampling_rate / 1000) + 1

        # Build model (inference only)
        self.model = AudioJEPA(
            sample_rate=self.sampling_rate,
            n_mels=self._n_mels,
            target_time_bins=self._target_time_bins,
            max_seconds=self._max_seconds,
            patch_size=self._patch_size,
            embed_dim=self._embed_dim,
            encoder_depth=12,
            num_heads=12,
            mlp_ratio=4.0,
            use_flash_attn=True,
            use_eos_token=True,
        )

        # Optional FSQ quantization layer
        if fsq_levels is not None:
            self.fsq = FiniteScalarQuantizer(levels=fsq_levels, dim=self.output_dim)
        else:
            self.fsq = None

        # Skip data-dependent ops when inside HuggingFace from_pretrained
        # (init_empty_weights context puts parameters on the meta device).
        _on_meta = next(self.model.parameters()).device.type == "meta"
        if not _on_meta:
            self._load_checkpoint()
            self.eval()
            if torch.cuda.is_available():
                self.cuda()

    def _load_checkpoint(self):
        """Download (if needed) and load encoder weights from HuggingFace Hub."""
        checkpoint_path = hf_hub_download(repo_id=_HF_REPO_ID, filename=_HF_FILENAME)

        logger.info(f"Loading encoder weights: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint

        # Filter out training-only module weights
        _EXCLUDED_PREFIXES = ('target_encoder.', 'predictor.', 'criterion.')
        state_dict = {
            k: v for k, v in state_dict.items()
            if not k.startswith(_EXCLUDED_PREFIXES)
        }

        self.model.load_state_dict(state_dict, strict=True)
        logger.info(f"Successfully loaded {len(state_dict)} parameter tensors (inference-only)")

    def forward(self, audio: torch.Tensor, attention_mask: torch.Tensor = None):
        """Encode audio waveforms to frame-level features.

        Args:
            audio: Input waveform tensor of shape [B, T] at 16000 Hz.
            attention_mask: Optional [B, T] mask (1=valid, 0=padding).

        Returns:
            Tuple of:
            - Frame features [B, num_patches_t, embed_dim] averaged over frequency.
              When FSQ is enabled, features are quantized indices (cast to float).
              When FSQ is disabled, features are continuous embeddings.
            - Output attention mask [B, num_patches_t] or None if all frames valid.
        """
        if audio.ndim == 1:
            audio = audio.unsqueeze(0)

        B = audio.shape[0]
        original_T = audio.shape[-1]

        # Flash attention requires CUDA + bfloat16; move inputs to model device.
        input_device = audio.device
        model_device = next(self.parameters()).device
        audio = audio.to(model_device)

        # Compute wav_lengths for padding-aware encoding
        if attention_mask is not None:
            wav_lengths = attention_mask.sum(dim=-1).long().to(model_device)  # [B]
        else:
            wav_lengths = torch.full((B,), original_T, dtype=torch.long, device=model_device)

        # Ensure waveforms are long enough for the mel spectrogram fbank window
        if audio.shape[-1] < self._min_input_samples:
            audio = torch.nn.functional.pad(audio, (0, self._min_input_samples - audio.shape[-1]))
        wav_lengths = wav_lengths.clamp(min=self._min_input_samples)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            patch_embeddings = self.model.encode(audio, wav_lengths=wav_lengths)
        patch_embeddings = patch_embeddings.float()

        # Reshape to [B, patches_t, patches_f, D] and average over frequency
        features = patch_embeddings.view(B, self._num_patches_t, self._num_patches_f, -1)
        features = features.mean(dim=2)  # [B, num_patches_t, embed_dim]

        # Optional FSQ quantization: output indices as feature vectors
        if self.fsq is not None:
            # FSQ expects [B, D, T] (channels-first)
            z = features.permute(0, 2, 1)       # [B, embed_dim, num_patches_t]
            _, indices, _ = self.fsq(z)          # indices: [B, T, D] (integer bin indices)
            features = indices.float()           # cast to float for downstream projectors

        num_output_frames = features.shape[1]

        # Move output back to caller's device
        features = features.to(input_device)

        # Compute output mask
        output_mask = self._compute_output_mask(
            B, original_T, num_output_frames, attention_mask, input_device
        )

        return features, output_mask

    def _compute_output_mask(self, batch_size, original_T, num_frames, attention_mask, device):
        """Compute output-level attention mask.

        Returns [B, T'] mask (1=valid, 0=padding) or None if all frames are valid.

        When the model uses an EOS token, the first padding frame is replaced with
        the learned <|endofspeech|> embedding and must be marked as valid (+1).
        """
        # Samples per time-patch
        samples_per_patch = (self._max_seconds * self.sampling_rate) / self._num_patches_t
        if attention_mask is not None:
            valid_samples = attention_mask.sum(dim=-1)  # [B]
            valid_frames = (valid_samples / samples_per_patch).long()
            # +1 for the EOS frame that replaces the first padding position
            valid_frames = torch.clamp(valid_frames + 1, max=num_frames)
            frame_indices = torch.arange(num_frames, device=device).unsqueeze(0)
            mask = (frame_indices < valid_frames.unsqueeze(1)).long()
            if mask.all():
                return None
            return mask

        # Check if audio was shorter than the full clip
        expected_samples = int(self._max_seconds * self.sampling_rate)
        if original_T < expected_samples:
            # +1 for the EOS frame
            valid_frames = min(int(original_T / samples_per_patch) + 1, num_frames)
            if valid_frames < num_frames:
                frame_indices = torch.arange(num_frames, device=device).unsqueeze(0)
                return (frame_indices < valid_frames).long().expand(batch_size, -1)

        return None
