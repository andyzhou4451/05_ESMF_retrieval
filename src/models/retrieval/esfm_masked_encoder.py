# -*- coding: utf-8 -*-
"""Masked fusion encoder with axial variable attention and perceiver reduction."""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, dim), nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class VariableAxialBlock(nn.Module):
    """Self-attention along variable/token axis for every spatial patch."""

    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, mlp_ratio=mlp_ratio, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,V,D,H,W]
        b, v, d, h, w = x.shape
        seq = x.permute(0, 3, 4, 1, 2).reshape(b * h * w, v, d)
        y = self.norm1(seq)
        y, _ = self.attn(y, y, y, need_weights=False)
        seq = seq + y
        seq = seq + self.mlp(self.norm2(seq))
        return seq.reshape(b, h, w, v, d).permute(0, 3, 4, 1, 2).contiguous()


class ESFMMaskedEncoder(nn.Module):
    """Concatenate heterogeneous tokens, mix variables, and reduce to latent variables."""

    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        axial_depth: int = 1,
        latent_variables: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.latent_variables = int(latent_variables)
        self.axial = nn.ModuleList([
            VariableAxialBlock(self.embed_dim, int(num_heads), mlp_ratio=mlp_ratio, dropout=dropout)
            for _ in range(int(axial_depth))
        ])
        self.latent_query = nn.Parameter(torch.empty(1, self.latent_variables, self.embed_dim))
        self.cross_norm_q = nn.LayerNorm(self.embed_dim)
        self.cross_norm_kv = nn.LayerNorm(self.embed_dim)
        self.cross = nn.MultiheadAttention(self.embed_dim, num_heads=int(num_heads), dropout=dropout, batch_first=True)
        self.out_norm = nn.LayerNorm(self.embed_dim)
        self.out_mlp = MLP(self.embed_dim, mlp_ratio=mlp_ratio, dropout=dropout)
        nn.init.trunc_normal_(self.latent_query, std=0.02)

    def forward(self, token_list: List[torch.Tensor], mask_list: List[torch.Tensor] | None = None) -> torch.Tensor:
        if not token_list:
            raise ValueError("token_list is empty; at least one sensor observation is required.")
        x = torch.cat(token_list, dim=1)  # [B,V,D,H,W]
        for block in self.axial:
            x = block(x)
        b, v, d, h, w = x.shape
        kv = x.permute(0, 3, 4, 1, 2).reshape(b * h * w, v, d)
        query = self.latent_query.expand(b * h * w, -1, -1).to(dtype=kv.dtype, device=kv.device)
        y, _ = self.cross(self.cross_norm_q(query), self.cross_norm_kv(kv), self.cross_norm_kv(kv), need_weights=False)
        y = query + y
        y = y + self.out_mlp(self.out_norm(y))
        return y.reshape(b, h, w, self.latent_variables, d).permute(0, 3, 4, 1, 2).contiguous()
