# -*- coding: utf-8 -*-
"""Individual variable tokenization for heterogeneous gridded observations."""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ESFMVariableTokenizer(nn.Module):
    """Patch-tokenize every sensor variable independently.

    Input is [B,T,C,H,W].  The same 2-channel patch tokenizer is shared by all
    variables; variable identity is supplied by embeddings rather than by fixed
    input channel positions. Missing patches are replaced by a learnable NaN
    token, following the ESFM missing-data idea.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        patch_size: int = 4,
        max_variables: int = 512,
        max_times: int = 64,
        missing_threshold: float = 0.05,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.patch_size = int(patch_size)
        self.max_variables = int(max_variables)
        self.max_times = int(max_times)
        self.missing_threshold = float(missing_threshold)
        self.patch_embed = nn.Conv2d(2, self.embed_dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.variable_embed = nn.Embedding(self.max_variables, self.embed_dim)
        self.time_embed = nn.Embedding(self.max_times, self.embed_dim)
        self.nan_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim, 1, 1))
        self.norm = nn.LayerNorm(self.embed_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.patch_embed.weight, std=0.02)
        if self.patch_embed.bias is not None:
            nn.init.zeros_(self.patch_embed.bias)
        nn.init.trunc_normal_(self.variable_embed.weight, std=0.02)
        nn.init.trunc_normal_(self.time_embed.weight, std=0.02)
        nn.init.trunc_normal_(self.nan_token, std=0.02)

    def _pad(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        h, w = x.shape[-2:]
        pad_h = (self.patch_size - h % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - w % self.patch_size) % self.patch_size
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        return x, (pad_h, pad_w)

    def forward(self, values: torch.Tensor, masks: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Tokenize observations.

        Args:
            values: [B,T,C,H,W] normalized or raw values with missing positions zero-filled.
            masks:  [B,T,C,H,W] 1 for observed and 0 for missing. [B,T,1,H,W]
                is also accepted and will be broadcast.

        Returns:
            tokens: [B,T*C,D,Hp,Wp]
            patch_mask: [B,T*C,1,Hp,Wp], 1 when enough observed pixels exist in patch.
        """
        if values.dim() == 4:
            values = values.unsqueeze(1)
        if masks.dim() == 4:
            masks = masks.unsqueeze(1)
        if values.dim() != 5:
            raise ValueError(f"values must be [B,T,C,H,W] or [B,C,H,W], got {tuple(values.shape)}")
        if masks.shape[2] == 1 and values.shape[2] > 1:
            masks = masks.expand(values.shape[0], values.shape[1], values.shape[2], values.shape[3], values.shape[4])
        if masks.shape != values.shape:
            raise ValueError(f"masks shape {tuple(masks.shape)} must match values shape {tuple(values.shape)}")

        b, t, c, h, w = values.shape
        if c > self.max_variables:
            raise ValueError(f"Observed channels C={c} exceed max_variables={self.max_variables}; increase model.max_variables.")
        if t > self.max_times:
            raise ValueError(f"Observation time steps T={t} exceed max_times={self.max_times}; increase model.max_times.")

        x = torch.stack([values * masks, masks], dim=3)  # [B,T,C,2,H,W]
        x = x.reshape(b * t * c, 2, h, w)
        x, _ = self._pad(x)
        tokens = self.patch_embed(x)  # [B*T*C,D,Hp,Wp]
        hp, wp = tokens.shape[-2:]

        patch_mask_in = masks.reshape(b * t * c, 1, h, w)
        patch_mask_in, _ = self._pad(patch_mask_in)
        patch_frac = F.avg_pool2d(patch_mask_in, kernel_size=self.patch_size, stride=self.patch_size)
        patch_mask = (patch_frac > self.missing_threshold).to(tokens.dtype)

        tokens = tokens.reshape(b, t, c, self.embed_dim, hp, wp).reshape(b, t * c, self.embed_dim, hp, wp)
        patch_mask = patch_mask.reshape(b, t * c, 1, hp, wp)

        var_ids = torch.arange(c, device=values.device).view(1, 1, c).expand(b, t, c).reshape(b, t * c)
        time_ids = torch.arange(t, device=values.device).view(1, t, 1).expand(b, t, c).reshape(b, t * c)
        tokens = tokens + self.variable_embed(var_ids).transpose(1, 2).unsqueeze(-1).unsqueeze(-1).transpose(1, 2)
        tokens = tokens + self.time_embed(time_ids).transpose(1, 2).unsqueeze(-1).unsqueeze(-1).transpose(1, 2)

        nan = self.nan_token.to(dtype=tokens.dtype, device=tokens.device)
        tokens = torch.where(patch_mask.bool(), tokens, nan.expand(b, t * c, self.embed_dim, hp, wp))
        tokens = self.norm(tokens.permute(0, 1, 3, 4, 2)).permute(0, 1, 4, 2, 3).contiguous()
        return tokens, patch_mask
