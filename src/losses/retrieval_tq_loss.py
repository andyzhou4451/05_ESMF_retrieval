# -*- coding: utf-8 -*-
"""Loss for 13-level temperature and specific humidity retrieval."""
from __future__ import annotations

from typing import Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class RetrievalTQLoss(nn.Module):
    """Weighted T/Q profile loss.

    The expected channel order is:
    [t-50, ..., t-1000, q-50, ..., q-1000].
    """

    def __init__(
        self,
        type: str = "mse",
        delta: float = 0.1,
        w_t: float = 1.0,
        w_q: float = 1.0,
        pressure_levels: Sequence[int] = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000),
        level_weights: Optional[Sequence[float]] = None,
        q_log_transform: bool = False,
        reduction_eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.loss_type = str(type).lower()
        self.delta = float(delta)
        self.w_t = float(w_t)
        self.w_q = float(w_q)
        self.pressure_levels = list(map(int, pressure_levels))
        self.q_log_transform = bool(q_log_transform)
        self.reduction_eps = float(reduction_eps)
        if level_weights is None:
            weights = torch.ones(len(self.pressure_levels), dtype=torch.float32)
        else:
            if len(level_weights) != len(self.pressure_levels):
                raise ValueError("level_weights length must equal number of pressure levels")
            weights = torch.tensor(list(level_weights), dtype=torch.float32)
        self.register_buffer("level_weights", weights.view(1, -1, 1, 1), persistent=False)

    def _split(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.dim() == 5:
            # [B,2,13,H,W]
            return x[:, 0], x[:, 1]
        if x.dim() != 4:
            raise ValueError(f"Expected [B,26,H,W] or [B,2,13,H,W], got {tuple(x.shape)}")
        nlev = len(self.pressure_levels)
        if x.shape[1] != 2 * nlev:
            raise ValueError(f"Expected {2*nlev} channels, got {x.shape[1]}")
        return x[:, :nlev], x[:, nlev:]

    def _elementwise(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.loss_type == "mse":
            return (pred - target).pow(2)
        if self.loss_type == "huber":
            return F.huber_loss(pred, target, delta=self.delta, reduction="none")
        if self.loss_type in {"l1", "mae"}:
            return (pred - target).abs()
        raise ValueError(f"Unsupported retrieval loss type: {self.loss_type}")

    def _reduce(self, loss: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        weights = self.level_weights.to(device=loss.device, dtype=loss.dtype)
        loss = loss * weights
        if mask is not None:
            loss = loss * mask
            denom = (mask * weights).sum().clamp_min(self.reduction_eps)
        else:
            denom = torch.numel(loss) / loss.shape[1] * weights.sum().clamp_min(self.reduction_eps)
        return loss.sum() / denom

    def forward(self, pred: torch.Tensor, target: torch.Tensor, target_mask: Optional[torch.Tensor] = None) -> Mapping[str, torch.Tensor]:
        pred_t, pred_q = self._split(pred)
        tgt_t, tgt_q = self._split(target)
        mask_t = mask_q = None
        if target_mask is not None:
            mask_t, mask_q = self._split(target_mask)
        if self.q_log_transform:
            pred_q = torch.log1p(torch.clamp(pred_q, min=0.0))
            tgt_q = torch.log1p(torch.clamp(tgt_q, min=0.0))
        loss_t = self._reduce(self._elementwise(pred_t, tgt_t), mask_t)
        loss_q = self._reduce(self._elementwise(pred_q, tgt_q), mask_q)
        total = self.w_t * loss_t + self.w_q * loss_q
        return {"loss": total, "temperature_loss": loss_t, "humidity_loss": loss_q}
