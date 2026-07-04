#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Synthetic forward/backward smoke test for the retrieval model.

This test does not require /public02 data.  It verifies that the ESFM-style model,
loss and backward pass are internally consistent before launching a long Slurm job.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.losses.retrieval_tq_loss import RetrievalTQLoss
from src.models.retrieval.esfm_xichen_retrieval import ESFMXichenRetrieval


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Synthetic ESFM retrieval smoke test")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--height", type=int, default=32)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--time-steps", type=int, default=2)
    parser.add_argument("--channels", type=int, default=2)
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--patch-size", type=int, default=4)
    parser.add_argument("--tokens-per-sensor", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    sensors = {"satellite": ["atms", "amsua", "mhs", "hrs4"], "conventional": ["gdas_prebufr"]}
    model = ESFMXichenRetrieval(
        sensors=sensors,
        output_grid=[args.height, args.width],
        embed_dim=args.embed_dim,
        depths=[1, 1, 1],
        num_heads=4,
        patch_size=args.patch_size,
        latent_variables=4,
        tokens_per_sensor=args.tokens_per_sensor,
        mlp_ratio=2.0,
    ).to(device)
    observations = {
        sensor: torch.randn(args.batch_size, args.time_steps, args.channels, args.height, args.width, device=device)
        for sensor in ["atms", "amsua", "mhs", "hrs4", "gdas_prebufr"]
    }
    masks = {sensor: torch.ones_like(values) for sensor, values in observations.items()}
    target = torch.randn(args.batch_size, 26, args.height, args.width, device=device)
    target_mask = torch.ones_like(target)
    loss_fn = RetrievalTQLoss().to(device)
    pred = model({"observations": observations, "masks": masks})
    loss = loss_fn(pred, target, target_mask)["loss"]
    loss.backward()
    print(f"OK pred_shape={tuple(pred.shape)} loss={float(loss.detach().cpu()):.6f} device={device}")


if __name__ == "__main__":
    main()
