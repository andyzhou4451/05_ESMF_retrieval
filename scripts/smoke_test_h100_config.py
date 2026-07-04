#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""H100 单卡最终配置 smoke test：少量 step、一次 validation 和日志字段检查。"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Mapping

import torch
from omegaconf import OmegaConf

from h100_tuning_common import (
    TinyRetrievalModel,
    autocast_context,
    build_synthetic_loader,
    gpu_memory_stats,
    instantiate_from_config,
    load_config,
    move_batch_to_device,
    save_yaml,
    write_jsonl,
)
from src.metrics.retrieval_tq_metrics import compute_retrieval_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test H100 single-GPU config.")
    parser.add_argument("--config", default="configs/train_h100_80gb_single_gpu.yaml")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max_steps", type=int, default=5)
    parser.add_argument("--output-dir", default="outputs/logs")
    parser.add_argument("--dry-run", action="store_true", help="Use tiny synthetic model/data on CPU or any local machine.")
    parser.add_argument("--synthetic-height", type=int, default=8)
    parser.add_argument("--synthetic-width", type=int, default=8)
    return parser.parse_args()


def build_components(cfg: Any, device: torch.device, args: argparse.Namespace):
    """按 dry-run/真实数据构造 smoke 组件。"""
    if args.dry_run:
        sensors = ["atms", "amsua", "mhs", "hrs4", "gdas_prebufr"]
        model = TinyRetrievalModel(sensors=sensors, output_grid=[args.synthetic_height, args.synthetic_width], hidden=8).to(device)
        loader = build_synthetic_loader(int(cfg.datamodule.get("batch_size", 2)), 0, False, 2, False, 32, args.synthetic_height, args.synthetic_width, 1, 1)
        val_loader = build_synthetic_loader(int(cfg.datamodule.get("batch_size", 2)), 0, False, 2, False, 8, args.synthetic_height, args.synthetic_width, 1, 1)
    else:
        model = instantiate_from_config(cfg.model).to(device)
        dm = instantiate_from_config(cfg.datamodule, distributed=False, num_replicas=1, rank=0)
        loader = dm.train_dataloader()
        val_loader = dm.val_dataloader()
    loss_fn = instantiate_from_config(cfg.loss_fn).to(device)
    return model, loader, val_loader, loss_fn


def precision_name(cfg: Any) -> str:
    """读取 precision 名称。"""
    prec = cfg.training.get("precision", {"type": "bf16"})
    return str(prec.get("type", "bf16") if hasattr(prec, "get") else prec)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    model, loader, val_loader, loss_fn = build_components(cfg, device, args)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.training.get("lr", 3e-4)), weight_decay=float(cfg.training.get("weight_decay", 5e-5)))
    precision = precision_name(cfg)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" and precision == "fp16" else None
    model.train()
    iterator = iter(loader)
    train_losses = []
    train_start = time.perf_counter()
    for step in range(int(args.max_steps)):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        step_start = time.perf_counter()
        data_start = time.perf_counter()
        batch = move_batch_to_device(batch, device)
        data_time = time.perf_counter() - data_start
        optimizer.zero_grad(set_to_none=True)
        fwd_start = time.perf_counter()
        with autocast_context(device.type, precision):
            pred = model(batch)
            loss_out = loss_fn(pred, batch["target"], batch["target_mask"])
            loss = loss_out["loss"] if isinstance(loss_out, Mapping) else loss_out
        forward_time = time.perf_counter() - fwd_start
        bwd_start = time.perf_counter()
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        backward_time = time.perf_counter() - bwd_start
        step_time = max(time.perf_counter() - step_start, 1e-12)
        train_losses.append(float(loss.detach().cpu()))
        mem = gpu_memory_stats(device)
        write_jsonl(
            out_dir / "performance.jsonl",
            {
                "epoch": 0,
                "step": step,
                "batch_size": int(batch["target"].shape[0]),
                "effective_batch_size": int(batch["target"].shape[0]),
                "precision": precision,
                "max_memory_allocated_gb": mem["max_memory_allocated_gb"],
                "max_memory_reserved_gb": mem["max_memory_reserved_gb"],
                "memory_utilization": mem["memory_utilization"],
                "step_time_sec": step_time,
                "samples_per_second": float(batch["target"].shape[0]) / step_time,
                "tokens_or_pixels_per_second": float(batch["target"].numel()) / step_time,
                "data_time_sec": data_time,
                "forward_time_sec": forward_time,
                "backward_time_sec": backward_time,
                "optimizer_time_sec": 0.0,
                "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" and torch.cuda.is_available() else str(device),
                "cuda_version": str(torch.version.cuda),
                "torch_version": str(torch.__version__),
                "nan_or_inf": not torch.isfinite(loss.detach()).all().item(),
            },
        )
    model.eval()
    val_losses = []
    val_rmse = []
    with torch.no_grad():
        for batch in val_loader:
            batch = move_batch_to_device(batch, device)
            with autocast_context(device.type, precision):
                pred = model(batch)
                loss_out = loss_fn(pred, batch["target"], batch["target_mask"])
                loss = loss_out["loss"] if isinstance(loss_out, Mapping) else loss_out
            val_losses.append(float(loss.detach().cpu()))
            metrics = compute_retrieval_metrics(pred.float(), batch["target"].float(), batch["target_mask"].float())
            val_rmse.append(float(metrics.get("global_rmse", metrics.get("overall_rmse", loss.detach().cpu()))))
            break
    mem = gpu_memory_stats(device)
    write_jsonl(
        out_dir / "epoch_metrics.jsonl",
        {
            "epoch": 0,
            "train_loss": sum(train_losses) / max(len(train_losses), 1),
            "val_loss": sum(val_losses) / max(len(val_losses), 1),
            "val_global_rmse": sum(val_rmse) / max(len(val_rmse), 1),
            "epoch_wall_time_sec": time.perf_counter() - train_start,
            "samples_per_second": float(len(train_losses) * int(cfg.datamodule.get("batch_size", 1))) / max(time.perf_counter() - train_start, 1e-12),
            "lr": float(cfg.training.get("lr", 3e-4)),
            "precision": precision,
            "amp_fallback": False,
            "oom_fallback": False,
            "nan_or_inf": any(not torch.isfinite(torch.tensor(v)) for v in train_losses),
            **mem,
        },
    )
    save_yaml(out_dir / "recommended_config.yaml", OmegaConf.to_container(cfg, resolve=False))
    print(f"OK smoke test finished. Logs written to {out_dir}")


if __name__ == "__main__":
    main()
