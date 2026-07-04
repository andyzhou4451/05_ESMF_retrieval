#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""基于 Tuning Playbook 思路的 LR/weight_decay/warmup/grad_clip 短跑 sweep。"""
from __future__ import annotations

import argparse
import gc
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, Mapping

import torch
from omegaconf import OmegaConf

from h100_tuning_common import (
    TinyRetrievalModel,
    autocast_context,
    build_synthetic_loader,
    instantiate_from_config,
    load_config,
    move_batch_to_device,
    save_yaml,
    set_nested,
    write_json,
    write_rows_csv,
)
from src.metrics.retrieval_tq_metrics import compute_retrieval_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Short-run hyperparameter sweep for H100 single-GPU retrieval training.")
    parser.add_argument("--config", default="outputs/h100_tuning/recommended_config.yaml")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", default="outputs/h100_tuning")
    parser.add_argument("--dry-run", action="store_true", help="Use tiny synthetic data/model for CI/local validation.")
    parser.add_argument("--max-trials", type=int, default=None)
    parser.add_argument("--short-run-steps", type=int, default=None)
    parser.add_argument("--synthetic-height", type=int, default=8)
    parser.add_argument("--synthetic-width", type=int, default=8)
    return parser.parse_args()


def log_uniform(rng: random.Random, low: float, high: float) -> float:
    """对数均匀采样学习率。"""
    return math.exp(rng.uniform(math.log(low), math.log(high)))


def build_trials(cfg: Any, max_trials: int | None) -> list[dict[str, Any]]:
    """准随机生成 hparam trials。"""
    tune = cfg.get("tuning", {})
    lr_cfg = tune.get("lr_sweep", {})
    wd_cfg = tune.get("weight_decay_sweep", {})
    warmup_cfg = tune.get("warmup_sweep", {})
    clip_cfg = tune.get("gradient_clip_sweep", {})
    num_trials = int(max_trials or lr_cfg.get("num_trials", 12))
    rng = random.Random(int(tune.get("seed", 1024)))
    wd_values = list(wd_cfg.get("values", [0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3]))
    warmup_values = list(warmup_cfg.get("values", [0, 500, 1000, 2000, 4000]))
    clip_values = list(clip_cfg.get("values", [None, 1.0, 5.0]))
    trials = []
    for i in range(num_trials):
        trials.append(
            {
                "trial_index": i,
                "lr": log_uniform(rng, float(lr_cfg.get("min_lr", 1e-6)), float(lr_cfg.get("max_lr", 3e-3))),
                "weight_decay": float(rng.choice(wd_values)),
                "warmup_steps": int(rng.choice(warmup_values) or 0),
                "grad_clip_norm": rng.choice(clip_values),
            }
        )
    return trials


def build_model_loader_loss(cfg: Any, device: torch.device, dry_run: bool, args: argparse.Namespace):
    """构造 model、loader、val_loader、loss_fn。"""
    if dry_run:
        sensors = ["atms", "amsua", "mhs", "hrs4", "gdas_prebufr"]
        model = TinyRetrievalModel(sensors=sensors, output_grid=[args.synthetic_height, args.synthetic_width], hidden=8).to(device)
        batch_size = int(cfg.datamodule.get("batch_size", 2))
        loader = build_synthetic_loader(batch_size, 0, False, 2, False, length=64, height=args.synthetic_height, width=args.synthetic_width, time_steps=1, channels=1)
        val_loader = build_synthetic_loader(batch_size, 0, False, 2, False, length=16, height=args.synthetic_height, width=args.synthetic_width, time_steps=1, channels=1)
    else:
        model = instantiate_from_config(cfg.model).to(device)
        dm = instantiate_from_config(cfg.datamodule, distributed=False, num_replicas=1, rank=0)
        loader = dm.train_dataloader()
        val_loader = dm.val_dataloader()
    loss_fn = instantiate_from_config(cfg.loss_fn).to(device)
    return model, loader, val_loader, loss_fn


def run_trial(cfg: Any, trial: Mapping[str, Any], device: torch.device, dry_run: bool, args: argparse.Namespace) -> dict[str, Any]:
    """执行一个短跑 trial。"""
    row: Dict[str, Any] = dict(trial)
    row.update({"oom": False, "nan_or_inf": False, "diverged": False, "error": ""})
    steps = int(args.short_run_steps or cfg.tuning.lr_sweep.get("short_run_steps", 500))
    if dry_run:
        steps = min(steps, 4)
    try:
        if device.type == "cuda":
            torch.cuda.set_device(device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        model, loader, val_loader, loss_fn = build_model_loader_loss(cfg, device, dry_run, args)
        precision = str(cfg.training.get("precision", {}).get("type", "bf16") if hasattr(cfg.training.get("precision", {}), "get") else cfg.training.get("precision", "bf16"))
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(trial["lr"]),
            betas=tuple(cfg.training.get("betas", [0.9, 0.95])),
            weight_decay=float(trial["weight_decay"]),
            fused=(device.type == "cuda" and bool(cfg.training.get("fused_adamw", False))),
        )
        scaler = torch.amp.GradScaler("cuda") if (device.type == "cuda" and precision == "fp16") else None
        iterator = iter(loader)
        train_losses = []
        start = time.perf_counter()
        model.train()
        for step in range(steps):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            batch = move_batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device.type, precision):
                pred = model(batch)
                loss_out = loss_fn(pred, batch["target"], batch["target_mask"])
                loss = loss_out["loss"] if isinstance(loss_out, Mapping) else loss_out
            if not torch.isfinite(loss.detach()).all().item():
                row["nan_or_inf"] = True
                row["diverged"] = True
                break
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            else:
                loss.backward()
            clip = trial.get("grad_clip_norm")
            if clip is not None and float(clip) > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip))
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
            if len(train_losses) > 5 and train_losses[-1] > 10.0 * max(train_losses[0], 1e-12):
                row["diverged"] = True
                break
        model.eval()
        val_losses = []
        val_rmse = []
        with torch.no_grad():
            for i, batch in enumerate(val_loader):
                if i >= 2:
                    break
                batch = move_batch_to_device(batch, device)
                with autocast_context(device.type, precision):
                    pred = model(batch)
                    loss_out = loss_fn(pred, batch["target"], batch["target_mask"])
                    loss = loss_out["loss"] if isinstance(loss_out, Mapping) else loss_out
                val_losses.append(float(loss.detach().cpu()))
                metrics = compute_retrieval_metrics(pred.float(), batch["target"].float(), batch["target_mask"].float())
                val_rmse.append(float(metrics.get("global_rmse", metrics.get("overall_rmse", loss.detach().cpu()))))
        elapsed = max(time.perf_counter() - start, 1e-12)
        row.update(
            {
                "train_loss_last": train_losses[-1] if train_losses else float("inf"),
                "train_loss_mean": sum(train_losses) / max(len(train_losses), 1),
                "val_loss": sum(val_losses) / max(len(val_losses), 1),
                "val_global_rmse": sum(val_rmse) / max(len(val_rmse), 1),
                "steps_completed": len(train_losses),
                "samples_per_second": float(len(train_losses) * int(cfg.datamodule.get("batch_size", 1)) / elapsed),
            }
        )
    except torch.cuda.OutOfMemoryError as exc:
        row["oom"] = True
        row["error"] = str(exc).split("\n")[0]
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        gc.collect()
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
    return row


def choose_best(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """选择稳定且验证指标最优的 trial。"""
    valid = [r for r in rows if not r.get("oom") and not r.get("nan_or_inf") and not r.get("diverged") and math.isfinite(float(r.get("val_global_rmse", float("inf"))))]
    if not valid:
        return None
    valid.sort(key=lambda r: (float(r.get("val_global_rmse", float("inf"))), -float(r.get("samples_per_second", 0.0))))
    return valid[0]


def write_recommended(cfg: Any, best: dict[str, Any], out_path: Path) -> None:
    """把 hparam sweep 最优结果写回 recommended_config.yaml。"""
    out = OmegaConf.to_container(cfg, resolve=False)
    set_nested(out, "training.lr", float(best["lr"]))
    set_nested(out, "training.weight_decay", float(best["weight_decay"]))
    set_nested(out, "training.warmup_steps", int(best["warmup_steps"]))
    set_nested(out, "training.max_grad_norm", best.get("grad_clip_norm"))
    set_nested(out, "training.grad_clip_norm", best.get("grad_clip_norm"))
    set_nested(out, "optimizer.lr", float(best["lr"]))
    set_nested(out, "optimizer.weight_decay", float(best["weight_decay"]))
    set_nested(out, "scheduler.warmup_steps", int(best["warmup_steps"]))
    save_yaml(out_path, out)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    trials = build_trials(cfg, args.max_trials)
    output_dir = Path(args.output_dir)
    rows = []
    for trial in trials:
        print(f"trial {trial}", flush=True)
        row = run_trial(cfg, trial, device, args.dry_run, args)
        rows.append(row)
        write_rows_csv(output_dir / "hparam_sweep.csv", rows)
        write_json(output_dir / "hparam_sweep.json", rows)
    best = choose_best(rows)
    if best:
        write_recommended(cfg, best, output_dir / "recommended_config.yaml")
    summary_lines = ["# H100 hparam sweep summary", "", f"dry_run: {args.dry_run}"]
    if best:
        summary_lines.append(f"best_trial: {best}")
        lrs = [float(r["lr"]) for r in rows if not r.get("oom") and not r.get("nan_or_inf")]
        if lrs and (abs(best["lr"] - min(lrs)) < 1e-12 or abs(best["lr"] - max(lrs)) < 1e-12):
            summary_lines.append("warning: best lr is on the search boundary; expand min_lr/max_lr and rerun.")
    else:
        summary_lines.append("No stable trial found; reduce max_lr, increase warmup, or enable stronger grad clipping.")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "hparam_summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(f"Saved hparam sweep to {output_dir}")


if __name__ == "__main__":
    main()
