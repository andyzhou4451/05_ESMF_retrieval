# -*- coding: utf-8 -*-
"""Decoder head for ERA5 13-level temperature and humidity retrieval."""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class ESFMRetrievalHead(nn.Module):
    """Map latent ESFM tokens to [B,26,181,360]."""

    def __init__(
        self,
        embed_dim: int,
        output_channels: int = 26,
        output_grid: Sequence[int] = (181, 360),
        hidden_ratio: float = 1.0,
        output_layout: str = "channels",
    ) -> None:
        super().__init__()
        self.output_channels = int(output_channels)
        self.output_grid = (int(output_grid[0]), int(output_grid[1]))
        self.output_layout = str(output_layout)
        hidden = max(32, int(embed_dim * hidden_ratio))
        self.head = nn.Sequential(
            nn.Conv2d(int(embed_dim), hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, self.output_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,Lv,D,Hp,Wp]
        if x.dim() != 5:
            raise ValueError(f"Retrieval head expects [B,Lv,D,H,W], got {tuple(x.shape)}")
        x = x.mean(dim=1)  # [B,D,Hp,Wp]
        # Decode at patch resolution first, then upsample the 26 physical channels.
        # This is significantly cheaper than running hidden Conv2d layers on 181x360.
        out = self.head(x)
        out = F.interpolate(out, size=self.output_grid, mode="bilinear", align_corners=False)
        if self.output_layout == "profile":
            b, c, h, w = out.shape
            if c != 26:
                raise ValueError("profile output layout requires output_channels=26")
            return out.reshape(b, 2, 13, h, w)
        return out
