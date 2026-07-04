#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Evaluate saved retrieval predictions against saved targets."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics.retrieval_tq_metrics import compute_retrieval_metrics  # noqa: E402


def load_array(path: str) -> torch.Tensor:
    arr = np.load(path)
    return torch.from_numpy(arr).float()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", required=True, help=".npy file with [N,26,H,W] or [26,H,W]")
    parser.add_argument("--target", required=True, help=".npy file with [N,26,H,W] or [26,H,W]")
    parser.add_argument("--mask", default=None, help="optional .npy mask")
    parser.add_argument("--output", default="logs/retrieval_eval_metrics.json")
    args = parser.parse_args()
    pred = load_array(args.pred)
    target = load_array(args.target)
    if pred.dim() == 3:
        pred = pred.unsqueeze(0)
    if target.dim() == 3:
        target = target.unsqueeze(0)
    mask = load_array(args.mask) if args.mask else torch.ones_like(target)
    if mask.dim() == 3:
        mask = mask.unsqueeze(0)
    metrics = compute_retrieval_metrics(pred, target, mask)
    out = {k: float(v.item()) for k, v in metrics.items()}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
