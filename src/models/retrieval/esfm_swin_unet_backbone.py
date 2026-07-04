# -*- coding: utf-8 -*-
"""Lightweight Aurora/3D-Swin-UNet-style backbone for retrieval.

The block keeps ESFM's 3D latent layout [latent-variable, lat, lon].  It uses
3D local mixing and an encoder/decoder skip topology so that the retrieval head
can be trained on 2 GPUs before replacing this module with the full official
ESFM/Aurora Swin3D implementation if desired.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelLayerNorm3d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [B,C,Z,H,W] -> norm over C
        return self.norm(x.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3).contiguous()


class SwinLike3DBlock(nn.Module):
    """Local 3D token mixer + MLP residual block.

    ``window_size`` is retained in the public API/config to keep parity with
    ESFM/Aurora configs; the current efficient implementation uses depthwise
    local 3D convolution as the window-local mixer.
    """

    def __init__(self, dim: int, mlp_ratio: float = 4.0, dropout: float = 0.0, window_size: int = 6) -> None:
        super().__init__()
        self.norm1 = ChannelLayerNorm3d(dim)
        self.local = nn.Conv3d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.proj = nn.Conv3d(dim, dim, kernel_size=1)
        self.norm2 = ChannelLayerNorm3d(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Conv3d(dim, hidden, kernel_size=1), nn.GELU(), nn.Dropout3d(dropout),
            nn.Conv3d(hidden, dim, kernel_size=1), nn.Dropout3d(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.proj(self.local(self.norm1(x)))
        x = x + self.mlp(self.norm2(x))
        return x


class ESFMSwinUNetBackbone(nn.Module):
    """3D encoder/decoder backbone over latent variable × latitude × longitude."""

    def __init__(
        self,
        embed_dim: int = 256,
        depths: Sequence[int] = (2, 2, 6, 2),
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        window_size: int = 6,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        depths = list(depths)
        if len(depths) < 1:
            raise ValueError("depths must contain at least one stage")
        self.stem = nn.Sequential(*[SwinLike3DBlock(self.embed_dim, mlp_ratio, dropout, window_size) for _ in range(depths[0])])
        self.down1 = nn.Conv3d(self.embed_dim, self.embed_dim, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        self.enc1 = nn.Sequential(*[SwinLike3DBlock(self.embed_dim, mlp_ratio, dropout, window_size) for _ in range(depths[1] if len(depths) > 1 else depths[0])])
        self.down2 = nn.Conv3d(self.embed_dim, self.embed_dim, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        mid_depth = depths[2] if len(depths) > 2 else depths[-1]
        self.mid = nn.Sequential(*[SwinLike3DBlock(self.embed_dim, mlp_ratio, dropout, window_size) for _ in range(mid_depth)])
        self.dec1 = nn.Sequential(*[SwinLike3DBlock(self.embed_dim, mlp_ratio, dropout, window_size) for _ in range(depths[-1])])
        self.dec0 = nn.Sequential(*[SwinLike3DBlock(self.embed_dim, mlp_ratio, dropout, window_size) for _ in range(depths[0])])
        self.skip1 = nn.Conv3d(self.embed_dim * 2, self.embed_dim, kernel_size=1)
        self.skip0 = nn.Conv3d(self.embed_dim * 2, self.embed_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # input [B,Lv,D,Hp,Wp], output same layout
        if x.dim() != 5:
            raise ValueError(f"Backbone expects [B,Lv,D,H,W], got {tuple(x.shape)}")
        x = x.permute(0, 2, 1, 3, 4).contiguous()  # [B,D,Lv,H,W]
        s0 = self.stem(x)
        s1 = self.enc1(self.down1(s0))
        z = self.mid(self.down2(s1))
        z = F.interpolate(z, size=s1.shape[-3:], mode="trilinear", align_corners=False)
        z = self.dec1(self.skip1(torch.cat([z, s1], dim=1)))
        z = F.interpolate(z, size=s0.shape[-3:], mode="trilinear", align_corners=False)
        z = self.dec0(self.skip0(torch.cat([z, s0], dim=1)))
        return z.permute(0, 2, 1, 3, 4).contiguous()
