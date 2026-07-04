# -*- coding: utf-8 -*-
"""ESFM-style heterogeneous observation fusion model for XiChen T/Q retrieval."""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

import torch
import torch.nn as nn

from .esfm_variable_tokenizer import ESFMVariableTokenizer
from .esfm_sensor_embedding import ESFMSensorEmbedding
from .esfm_masked_encoder import ESFMMaskedEncoder
from .esfm_swin_unet_backbone import ESFMSwinUNetBackbone
from .esfm_retrieval_head import ESFMRetrievalHead
from src.datamodules.retrieval.esfm_retrieval_dataset import normalize_sensor_list


class ESFMXichenRetrieval(nn.Module):
    """ATMS+AMSUA+MHS+HIRS4+GDAS PREPBUFR -> ERA5 T/Q profile.

    Forward accepts either ``model(batch)`` where batch contains ``observations``
    and ``masks``, or ``model(observations, masks)`` directly.  Output defaults
    to [B, 26, 181, 360], where channels 0..12 are temperature at the configured
    pressure levels and channels 13..25 are specific humidity.
    """

    def __init__(
        self,
        sensors: Sequence[str] = ("atms", "amsua", "mhs", "hrs4", "gdas_prebufr"),
        pressure_levels: Sequence[int] = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000),
        target_vars: Optional[Sequence[str]] = None,
        output_grid: Sequence[int] = (181, 360),
        output_channels: int = 26,
        output_layout: str = "channels",
        model_size: str = "base",
        model_sizes: Optional[Mapping[str, Any]] = None,
        embed_dim: Optional[int] = None,
        depths: Optional[Sequence[int]] = None,
        num_heads: Optional[Sequence[int] | int] = None,
        patch_size: Optional[int] = None,
        window_size: Optional[int] = None,
        latent_variables: int = 8,
        tokens_per_sensor: int = 4,
        max_variables: int = 512,
        max_times: int = 64,
        axial_depth: int = 1,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        use_variable_tokenization: bool = True,
        use_sensor_embedding: bool = True,
        use_missing_mask: bool = True,
        use_axial_attention: bool = True,
        pretrained: Optional[Mapping[str, Any]] = None,
        **_: Any,
    ) -> None:
        super().__init__()
        model_sizes = dict(model_sizes or {})
        size_cfg = dict(model_sizes.get(str(model_size), {}))
        self.embed_dim = int(embed_dim or size_cfg.get("embed_dim", 256))
        self.depths = list(depths or size_cfg.get("depths", [2, 2, 6, 2]))
        heads_cfg = num_heads if num_heads is not None else size_cfg.get("num_heads", [4, 8, 8, 16])
        self.num_heads = int(heads_cfg[-1] if isinstance(heads_cfg, (list, tuple)) else heads_cfg)
        self.patch_size = int(patch_size or size_cfg.get("patch_size", 4))
        self.window_size = int(window_size or size_cfg.get("window_size", 6))
        self.sensors = normalize_sensor_list(sensors)
        self.pressure_levels = list(map(int, pressure_levels))
        self.target_vars = list(target_vars or ([f"t-{p}" for p in self.pressure_levels] + [f"q-{p}" for p in self.pressure_levels]))
        self.output_channels = int(output_channels)
        if self.output_channels != len(self.target_vars):
            raise ValueError(f"output_channels={self.output_channels} must equal len(target_vars)={len(self.target_vars)}")
        self.use_sensor_embedding = bool(use_sensor_embedding)
        self.tokens_per_sensor = int(tokens_per_sensor)

        self.tokenizer = ESFMVariableTokenizer(
            embed_dim=self.embed_dim,
            patch_size=self.patch_size,
            max_variables=int(max_variables),
            max_times=int(max_times),
        )
        self.sensor_embedding = ESFMSensorEmbedding(self.sensors, self.embed_dim)
        self.encoder = ESFMMaskedEncoder(
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            axial_depth=int(axial_depth if use_axial_attention else 0),
            latent_variables=int(latent_variables),
            mlp_ratio=float(mlp_ratio),
            dropout=float(dropout),
        )
        self.backbone = ESFMSwinUNetBackbone(
            embed_dim=self.embed_dim,
            depths=self.depths,
            mlp_ratio=float(mlp_ratio),
            dropout=float(dropout),
            window_size=self.window_size,
        )
        self.retrieval_head = ESFMRetrievalHead(
            embed_dim=self.embed_dim,
            output_channels=self.output_channels,
            output_grid=output_grid,
            output_layout=output_layout,
        )


    def _reduce_sensor_tokens(self, tokens: torch.Tensor, patch_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Reduce many channel/time tokens from one sensor to a small fixed set.

        This keeps individual channel tokenization and missing-token replacement, but
        prevents variable-axis attention from scaling quadratically with hundreds of
        satellite/GDAS channels across several observation times.  Reduction is a
        mask-weighted grouped variable perceiver surrogate.
        """
        k = self.tokens_per_sensor
        if k <= 0 or tokens.shape[1] <= k:
            return tokens, patch_mask
        b, v, d, h, w = tokens.shape
        group = (v + k - 1) // k
        padded_v = group * k
        if padded_v != v:
            pad_tokens = torch.zeros(b, padded_v - v, d, h, w, dtype=tokens.dtype, device=tokens.device)
            pad_mask = torch.zeros(b, padded_v - v, 1, h, w, dtype=patch_mask.dtype, device=patch_mask.device)
            tokens = torch.cat([tokens, pad_tokens], dim=1)
            patch_mask = torch.cat([patch_mask, pad_mask], dim=1)
        tokens = tokens.reshape(b, k, group, d, h, w)
        patch_mask = patch_mask.reshape(b, k, group, 1, h, w)
        denom = patch_mask.sum(dim=2).clamp_min(1.0)
        reduced = (tokens * patch_mask).sum(dim=2) / denom
        reduced_mask = (patch_mask.sum(dim=2) > 0).to(tokens.dtype)
        return reduced, reduced_mask

    def forward(self, observations: Mapping[str, torch.Tensor] | Mapping[str, Any], masks: Optional[Mapping[str, torch.Tensor]] = None, **_: Any) -> torch.Tensor:
        # Allow model(batch) direct call.
        if masks is None and isinstance(observations, Mapping) and "observations" in observations:
            batch = observations
            masks = batch.get("masks")
            observations = batch["observations"]
        if masks is None:
            raise ValueError("masks must be provided when observations is not a full batch dict")

        token_list = []
        mask_list = []
        for sensor in self.sensors:
            if sensor not in observations:
                continue
            values = observations[sensor]
            sensor_masks = masks[sensor]
            if values.dim() == 4:
                values = values.unsqueeze(1)
            if sensor_masks.dim() == 4:
                sensor_masks = sensor_masks.unsqueeze(1)
            tokens, patch_mask = self.tokenizer(values, sensor_masks)
            tokens, patch_mask = self._reduce_sensor_tokens(tokens, patch_mask)
            if self.use_sensor_embedding:
                tokens = tokens + self.sensor_embedding(sensor, dtype=tokens.dtype, device=tokens.device)
            token_list.append(tokens)
            mask_list.append(patch_mask)
        latent = self.encoder(token_list, mask_list)
        latent = self.backbone(latent)
        return self.retrieval_head(latent)

    def load_pretrained(self, path: str, mode: str = "load_backbone", strict: bool = False, freeze_backbone: bool = False) -> Dict[str, Any]:
        """Load optional ESFM/XiChen weights without making them mandatory."""
        ckpt = torch.load(path, map_location="cpu")
        state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, Mapping) else ckpt
        if not isinstance(state, Mapping):
            raise TypeError(f"Checkpoint {path} does not contain a state_dict-like mapping")
        if mode == "load_backbone":
            allowed = ("tokenizer", "sensor_embedding", "encoder", "backbone")
            state = {k.replace("module.", "", 1): v for k, v in state.items() if k.replace("module.", "", 1).startswith(allowed)}
        elif mode == "load_full_then_replace_head":
            state = {k.replace("module.", "", 1): v for k, v in state.items() if not k.replace("module.", "", 1).startswith("retrieval_head")}
        elif mode in ("none", None):
            return {"missing_keys": [], "unexpected_keys": []}
        else:
            state = {k.replace("module.", "", 1): v for k, v in state.items()}
        result = self.load_state_dict(state, strict=bool(strict))
        if freeze_backbone:
            for name, param in self.named_parameters():
                if not name.startswith("retrieval_head"):
                    param.requires_grad_(False)
        return {"missing_keys": list(result.missing_keys), "unexpected_keys": list(result.unexpected_keys)}
