# -*- coding: utf-8 -*-
"""Metrics for ERA5 T/Q retrieval."""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch


def _split(x: torch.Tensor, nlev: int) -> tuple[torch.Tensor, torch.Tensor]:
    if x.dim() == 5:
        return x[:, 0], x[:, 1]
    return x[:, :nlev], x[:, nlev:]


def _masked_mean(x: torch.Tensor, mask: Optional[torch.Tensor], eps: float = 1e-8) -> torch.Tensor:
    if mask is None:
        return x.mean()
    return (x * mask).sum() / mask.sum().clamp_min(eps)


def latitude_weights(height: int, device=None, dtype=None) -> torch.Tensor:
    lat = torch.linspace(90.0, -90.0, steps=height, device=device, dtype=dtype)
    w = torch.cos(torch.deg2rad(lat)).clamp_min(0.0)
    return (w / w.mean().clamp_min(1e-8)).view(1, 1, height, 1)


def compute_retrieval_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    pressure_levels: Sequence[int] = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000),
) -> Dict[str, torch.Tensor]:
    nlev = len(pressure_levels)
    pred_t, pred_q = _split(pred, nlev)
    tgt_t, tgt_q = _split(target, nlev)
    mask_t = mask_q = None
    if mask is not None:
        mask_t, mask_q = _split(mask, nlev)

    err_t = pred_t - tgt_t
    err_q = pred_q - tgt_q
    out: Dict[str, torch.Tensor] = {}
    out["temperature_rmse"] = torch.sqrt(_masked_mean(err_t.pow(2), mask_t))
    out["humidity_rmse"] = torch.sqrt(_masked_mean(err_q.pow(2), mask_q))
    out["temperature_mae"] = _masked_mean(err_t.abs(), mask_t)
    out["humidity_mae"] = _masked_mean(err_q.abs(), mask_q)
    out["temperature_bias"] = _masked_mean(err_t, mask_t)
    out["humidity_bias"] = _masked_mean(err_q, mask_q)
    out["overall_rmse"] = torch.sqrt(_masked_mean(torch.cat([err_t, err_q], dim=1).pow(2), None if mask is None else torch.cat([mask_t, mask_q], dim=1)))

    lat_w = latitude_weights(pred_t.shape[-2], device=pred.device, dtype=pred.dtype)
    out["temperature_lat_weighted_rmse"] = torch.sqrt(_masked_mean(err_t.pow(2) * lat_w, mask_t))
    out["humidity_lat_weighted_rmse"] = torch.sqrt(_masked_mean(err_q.pow(2) * lat_w, mask_q))

    for i, p in enumerate(pressure_levels):
        mt = None if mask_t is None else mask_t[:, i:i+1]
        mq = None if mask_q is None else mask_q[:, i:i+1]
        out[f"t_rmse_{p}"] = torch.sqrt(_masked_mean(err_t[:, i:i+1].pow(2), mt))
        out[f"q_rmse_{p}"] = torch.sqrt(_masked_mean(err_q[:, i:i+1].pow(2), mq))
    return out
