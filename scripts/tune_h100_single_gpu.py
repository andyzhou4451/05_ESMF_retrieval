#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""单张 H100 80GB 的 batch/patch/precision/DataLoader 自动短跑 sweep。"""
from __future__ import annotations

import argparse
import gc
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

import torch
from omegaconf import OmegaConf

from h100_tuning_common import (
    PROJECT_ROOT,
    autocast_context,
    build_synthetic_loader,
    generate_quasi_random_candidates,
    gpu_memory_stats,
    instantiate_from_config,
    load_config,
    maybe_channels_last,
    maybe_compile,
    move_batch_to_device,
    percentile,
    query_gpu_utilization,
    save_yaml,
    select_recommended,
    set_nested,
    to_plain,
    write_json,
    write_rows_csv,
    TinyRetrievalModel,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="H100 single-GPU throughput/memory sweep for XiChen retrieval.")
    parser.add_argument("--config", default="configs/train_h100_80gb_single_gpu.yaml", help="Hydra-style YAML config path.")
    parser.add_argument("--device", default="cuda:0", help="Single GPU device, e.g. cuda:0.")
    parser.add_argument("--output-dir", default="outputs/h100_tuning", help="Directory for CSV/JSON/YAML outputs.")
    parser.add_argument("--warmup-steps", type=int, default=None, help="Override hardware.warmup_steps.")
    parser.add_argument("--benchmark-steps", type=int, default=None, help="Override hardware.benchmark_steps.")
    parser.add_argument("--dry-run", action="store_true", help="Use synthetic tiny data/model path for CI/local validation.")
    parser.add_argument("--max-trials", type=int, default=None, help="Limit number of candidate trials for smoke tests.")
    parser.add_argument("--synthetic-height", type=int, default=8)
    parser.add_argument("--synthetic-width", type=int, default=8)
    parser.add_argument("--synthetic-time-steps", type=int, default=1)
    parser.add_argument("--synthetic-channels", type=int, default=1)
    return parser.parse_args()


def configure_runtime(cfg: Any) -> None:
    """配置 H100 友好的 TF32/cuDNN/matmul 运行时选项。"""
    allow_tf32 = bool(cfg.get("precision", {}).get("allow_tf32", True)) if hasattr(cfg.get("precision", {}), "get") else True
    matmul_precision = str(cfg.get("precision", {}).get("matmul_precision", "high")) if hasattr(cfg.get("precision", {}), "get") else "high"
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision(matmul_precision)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        torch.backends.cudnn.benchmark = True


def build_model(cfg: Any, candidate: Mapping[str, Any], device: torch.device, dry_run: bool) -> torch.nn.Module:
    """按候选 patch_size/channels_last/compile 构建模型。"""
    if dry_run:
        sensors = ["atms", "amsua", "mhs", "hrs4", "gdas_prebufr"]
        output_grid = [int(cfg.get("synthetic_height", 8)), int(cfg.get("synthetic_width", 8))]
        model = TinyRetrievalModel(sensors=sensors, output_grid=output_grid, hidden=8).to(device)
    else:
        model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
        model_cfg.patch_size = int(candidate["patch_size"])
        model = instantiate_from_config(model_cfg).to(device)
    model = maybe_channels_last(model, bool(candidate.get("channels_last", False)))
    compile_allowed = bool(candidate.get("compile", False)) and device.type == "cuda" and not dry_run
    model, compile_error = maybe_compile(model, compile_allowed, str(cfg.precision.get("compile_mode", "max-autotune")))
    setattr(model, "_compile_error", compile_error)
    return model


def build_loader(cfg: Any, candidate: Mapping[str, Any], dry_run: bool, args: argparse.Namespace):
    """构造真实 DataLoader；dry-run 时使用合成数据。"""
    batch_size = int(candidate["batch_size"])
    num_workers = 0 if dry_run else int(candidate["num_workers"])
    prefetch_factor = int(candidate["prefetch_factor"])
    pin_memory = bool(candidate["pin_memory"])
    persistent_workers = bool(candidate["persistent_workers"])
    if dry_run:
        return build_synthetic_loader(
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=False,
            prefetch_factor=prefetch_factor,
            persistent_workers=False,
            length=max(batch_size * (int(args.warmup_steps or 1) + int(args.benchmark_steps or 2) + 2), 8),
            height=args.synthetic_height,
            width=args.synthetic_width,
            time_steps=args.synthetic_time_steps,
            channels=args.synthetic_channels,
        )
    dm_cfg = OmegaConf.create(OmegaConf.to_container(cfg.datamodule, resolve=True))
    dm_cfg.batch_size = batch_size
    dm_cfg.num_workers = num_workers
    dm_cfg.prefetch_factor = prefetch_factor
    dm_cfg.pin_memory = pin_memory
    dm_cfg.persistent_workers = persistent_workers
    dm_cfg.shuffle = True
    dm = instantiate_from_config(dm_cfg, distributed=False, num_replicas=1, rank=0)
    return dm.train_dataloader()


def next_batch(iterator: Iterable[Any], loader: Iterable[Any]):
    """从 DataLoader 取 batch，耗尽后重建 iterator。"""
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def run_candidate(cfg: Any, candidate: Mapping[str, Any], device: torch.device, args: argparse.Namespace) -> Dict[str, Any]:
    """运行一个候选配置，返回吞吐、显存和稳定性指标。"""
    row: Dict[str, Any] = dict(candidate)
    row.update({"oom": False, "nan_or_inf": False, "error": "", "compile_error": ""})
    warmup_steps = int(args.warmup_steps if args.warmup_steps is not None else cfg.hardware.get("warmup_steps", 10))
    benchmark_steps = int(args.benchmark_steps if args.benchmark_steps is not None else cfg.hardware.get("benchmark_steps", 30))
    device_type = device.type
    try:
        if device.type == "cuda":
            torch.cuda.set_device(device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        loader = build_loader(cfg, candidate, args.dry_run, args)
        model = build_model(cfg, candidate, device, args.dry_run)
        row["compile_error"] = getattr(model, "_compile_error", None) or ""
        loss_fn = instantiate_from_config(cfg.loss_fn).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(cfg.training.get("lr", 3e-4)),
            betas=tuple(cfg.training.get("betas", [0.9, 0.95])),
            weight_decay=float(cfg.training.get("weight_decay", 5e-5)),
            fused=(device.type == "cuda" and bool(cfg.training.get("fused_adamw", False))),
        )
        scaler = torch.amp.GradScaler("cuda") if (device.type == "cuda" and str(candidate["precision"]).lower() == "fp16") else None
        iterator = iter(loader)
        step_times = []
        data_times = []
        forward_times = []
        backward_times = []
        optimizer_times = []
        sample_count = 0
        pixel_count = 0
        model.train()
        total_steps = warmup_steps + benchmark_steps
        for step in range(total_steps):
            step_start = time.perf_counter()
            data_start = time.perf_counter()
            batch, iterator = next_batch(iterator, loader)
            batch = move_batch_to_device(batch, device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            data_time = time.perf_counter() - data_start
            batch_size = int(batch["target"].shape[0])
            optimizer.zero_grad(set_to_none=True)
            forward_start = time.perf_counter()
            with autocast_context(device_type, str(candidate["precision"])):
                pred = model(batch)
                loss_out = loss_fn(pred, batch["target"], batch["target_mask"])
                loss = loss_out["loss"] if isinstance(loss_out, Mapping) else loss_out
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            forward_time = time.perf_counter() - forward_start
            if not torch.isfinite(loss.detach()).all().item():
                row["nan_or_inf"] = True
                raise FloatingPointError("NaN/Inf loss detected")
            backward_start = time.perf_counter()
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            backward_time = time.perf_counter() - backward_start
            opt_start = time.perf_counter()
            if scaler is not None:
                scaler.unscale_(optimizer)
            max_grad_norm = float(cfg.training.get("max_grad_norm", cfg.training.get("grad_clip_norm", 1.0)))
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            optimizer_time = time.perf_counter() - opt_start
            step_time = time.perf_counter() - step_start
            if step >= warmup_steps:
                step_times.append(step_time)
                data_times.append(data_time)
                forward_times.append(forward_time)
                backward_times.append(backward_time)
                optimizer_times.append(optimizer_time)
                sample_count += batch_size
                pixel_count += int(batch["target"].numel())
        mem = gpu_memory_stats(device)
        total_time = max(sum(step_times), 1e-12)
        row.update(mem)
        row.update(
            {
                "effective_batch_size": int(candidate["batch_size"]),
                "step_time_mean": float(sum(step_times) / max(len(step_times), 1)),
                "step_time_p50": percentile(step_times, 0.50),
                "step_time_p90": percentile(step_times, 0.90),
                "samples_per_second": float(sample_count / total_time),
                "tokens_or_pixels_per_second": float(pixel_count / total_time),
                "data_time_sec": float(sum(data_times) / max(len(data_times), 1)),
                "forward_time_sec": float(sum(forward_times) / max(len(forward_times), 1)),
                "backward_time_sec": float(sum(backward_times) / max(len(backward_times), 1)),
                "optimizer_time_sec": float(sum(optimizer_times) / max(len(optimizer_times), 1)),
                "gpu_utilization": query_gpu_utilization(device),
                "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" and torch.cuda.is_available() else str(device),
                "cuda_version": str(torch.version.cuda),
                "torch_version": str(torch.__version__),
            }
        )
    except torch.cuda.OutOfMemoryError as exc:
        row["oom"] = True
        row["error"] = str(exc).split("\n")[0]
    except FloatingPointError as exc:
        row["nan_or_inf"] = True
        row["error"] = str(exc)
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        del_vars = [name for name in ("model", "optimizer", "loader", "loss_fn", "batch") if name in locals()]
        for name in del_vars:
            try:
                del locals()[name]
            except Exception:
                pass
        gc.collect()
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
    return row


def build_recommended_config(cfg: Any, recommended: Mapping[str, Any]) -> Dict[str, Any]:
    """将推荐候选写成可回滚、可复现的训练配置片段。"""
    out = OmegaConf.to_container(cfg, resolve=False)
    if not isinstance(out, dict):
        out = {}
    set_nested(out, "hardware.single_gpu", True)
    set_nested(out, "hardware.device", "cuda:0")
    set_nested(out, "training.single_gpu", True)
    set_nested(out, "training.distributed", False)
    set_nested(out, "training.device", "cuda")
    set_nested(out, "training.gradient_accumulation_steps", 1)
    set_nested(out, "training.precision.type", recommended["precision"])
    set_nested(out, "training.use_amp", str(recommended["precision"]).lower() != "fp32")
    set_nested(out, "training.compile.enabled", bool(recommended.get("compile", False)))
    set_nested(out, "training.compile.mode", "max-autotune")
    set_nested(out, "datamodule.batch_size", int(recommended["batch_size"]))
    set_nested(out, "datamodule.num_workers", int(recommended["num_workers"]))
    set_nested(out, "datamodule.prefetch_factor", int(recommended["prefetch_factor"]))
    set_nested(out, "datamodule.pin_memory", bool(recommended["pin_memory"]))
    set_nested(out, "datamodule.persistent_workers", bool(recommended["persistent_workers"]))
    set_nested(out, "model.patch_size", int(recommended["patch_size"]))
    set_nested(out, "precision.channels_last", bool(recommended.get("channels_last", False)))
    return out


def write_summary(output_dir: Path, rows: list[dict], recommended: Optional[dict], cfg: Any, dry_run: bool) -> None:
    """写调参 summary.md。"""
    lines = []
    lines.append("# H100 single-GPU tuning summary\n")
    lines.append(f"- dry_run: {dry_run}")
    lines.append(f"- torch_version: {torch.__version__}")
    lines.append(f"- cuda_version: {torch.version.cuda}")
    if torch.cuda.is_available():
        dev = torch.device(str(cfg.hardware.get("device", "cuda:0")))
        lines.append(f"- gpu_name: {torch.cuda.get_device_name(dev)}")
        lines.append(f"- total_memory_gb: {torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3):.2f}")
    else:
        lines.append("- gpu_name: unavailable in this runtime")
    lines.append("\n## Candidate results\n")
    for row in rows:
        lines.append(
            f"- bs={row.get('batch_size')} patch={row.get('patch_size')} precision={row.get('precision')} "
            f"workers={row.get('num_workers')} prefetch={row.get('prefetch_factor')} compile={row.get('compile')} "
            f"sps={float(row.get('samples_per_second', 0.0)):.3f} mem={float(row.get('memory_utilization', 0.0)):.3f} "
            f"oom={row.get('oom')} nan={row.get('nan_or_inf')} err={row.get('error', '')}"
        )
    lines.append("\n## Recommended configuration\n")
    if recommended:
        for key, value in recommended.items():
            lines.append(f"- {key}: {value}")
        lines.append("\n选择原则：先排除 OOM/NaN/Inf，再约束 reserved 显存不超过 max_memory_utilization 且保留 min_free_memory_gb，最后在接近最高吞吐的候选中选择更稳、更小显存压力的配置。")
    else:
        lines.append("未找到满足显存和稳定性约束的候选，请降低 batch_size/model_size 或关闭 compile 后重试。")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    cfg.synthetic_height = args.synthetic_height
    cfg.synthetic_width = args.synthetic_width
    configure_runtime(cfg)
    if args.device.startswith("cuda") and not torch.cuda.is_available() and not args.dry_run:
        raise RuntimeError("CUDA is unavailable. Use --dry-run for local CPU validation or run on the H100 node.")
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    default_batch = int(cfg.datamodule.get("batch_size", 1))
    candidates = generate_quasi_random_candidates(cfg, default_batch)
    if args.max_trials is not None:
        candidates = candidates[: max(1, int(args.max_trials))]
    output_dir = Path(args.output_dir)
    rows = []
    for index, candidate in enumerate(candidates):
        candidate = dict(candidate)
        print(f"[{index+1}/{len(candidates)}] {candidate}", flush=True)
        row = run_candidate(cfg, candidate, device, args)
        row["trial_index"] = index
        rows.append(row)
        write_rows_csv(output_dir / "batch_size_sweep.csv", rows)
        write_json(output_dir / "batch_size_sweep.json", rows)
        # 指数 batch 搜索遇到 OOM 后不直接停止，因为 patch/precision/compile 组合可能改变显存。
    max_util = float(cfg.hardware.get("max_memory_utilization", 0.94))
    min_free = float(cfg.hardware.get("min_free_memory_gb", 4.0))
    if args.dry_run and device.type != "cuda":
        max_util = 1.0
        min_free = 0.0
    recommended = select_recommended(rows, max_util=max_util, min_free_gb=min_free)
    if recommended:
        rec_cfg = build_recommended_config(cfg, recommended)
        save_yaml(output_dir / "recommended_config.yaml", rec_cfg)
    else:
        save_yaml(output_dir / "recommended_config.yaml", {"error": "no stable candidate", "rows": rows})
    write_summary(output_dir, rows, recommended, cfg, args.dry_run)
    print(f"Saved sweep results to {output_dir}")
    if recommended:
        print("Recommended:", recommended)
    else:
        print("No stable recommended configuration found.")


if __name__ == "__main__":
    main()
