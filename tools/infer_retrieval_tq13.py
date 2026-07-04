#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run retrieval inference with Hydra config and a checkpoint."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="logs/retrieval_predictions.npy")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    base = OmegaConf.load(args.config)
    cli = OmegaConf.from_dotlist(args.overrides)
    cfg = OmegaConf.merge(base, cli)
    # Resolve defaults manually only for simple use; production training uses main.py/Hydra.
    model = hydra.utils.instantiate(cfg.model, _recursive_=False)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state, strict=False)
    device = torch.device(args.device if torch.cuda.is_available() and "cuda" in args.device else "cpu")
    model.to(device).eval()
    datamodule = hydra.utils.instantiate(cfg.datamodule, _recursive_=False)
    loader = getattr(datamodule, f"{args.split}_dataloader")()
    preds = []
    with torch.no_grad():
        for batch in loader:
            batch["observations"] = {k: v.to(device) for k, v in batch["observations"].items()}
            batch["masks"] = {k: v.to(device) for k, v in batch["masks"].items()}
            pred = model(batch).detach().cpu().numpy()
            preds.append(pred)
    out = np.concatenate(preds, axis=0) if preds else np.empty((0, 26, 181, 360), dtype=np.float32)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, out)
    print(f"Saved predictions: {args.output} shape={out.shape}")


if __name__ == "__main__":
    main()
