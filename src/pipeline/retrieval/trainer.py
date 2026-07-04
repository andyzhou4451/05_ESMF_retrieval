# -*- coding: utf-8 -*-
"""ESFM-style 13 层温湿廓线反演训练器。"""
from __future__ import annotations

import csv
import json
import math
import os
import time
from contextlib import nullcontext
from typing import Any, Dict, Mapping, Optional

import hydra
import torch
import torch.distributed as dist

from src.metrics.retrieval_tq_metrics import compute_retrieval_metrics
from src.pipeline.base.trainer import BaseTrainer
from src.utils.device import normalize_device_type


class RetrievalTrainer(BaseTrainer):
    """ATMS/AMSUA/MHS/HIRS4/GDAS -> ERA5 T/Q 的单模型训练器。"""

    def _build_models(self) -> None:
        """实例化模型、加载可选预训练权重，并按配置启用 torch.compile。"""
        self.model = hydra.utils.instantiate(self.config.model, _recursive_=False).to(self.device)
        self._load_pretrain_ckpt()
        compile_cfg = self.training_config.get("compile", {})
        compile_enabled = bool(compile_cfg.get("enabled", False)) if hasattr(compile_cfg, "get") else False
        if compile_enabled and self.device_type_or_default() == "cuda" and hasattr(torch, "compile"):
            try:
                mode = str(compile_cfg.get("mode", "reduce-overhead"))
                fullgraph = bool(compile_cfg.get("fullgraph", False))
                dynamic = bool(compile_cfg.get("dynamic", False))
                self.model = torch.compile(self.model, mode=mode, fullgraph=fullgraph, dynamic=dynamic)
                if self.is_main:
                    self.log.info("torch.compile enabled: mode=%s, fullgraph=%s, dynamic=%s", mode, fullgraph, dynamic)
            except Exception as exc:
                if self.is_main:
                    self.log.warning("torch.compile failed; falling back to eager mode: %s", exc)

    def device_type_or_default(self) -> str:
        """在 BaseTrainer 设置 device_type 前，根据当前 device 字符串推断设备类型。"""
        device_str = str(self.device).lower()
        return normalize_device_type(device_str, allow_cpu=True)

    def _load_pretrain_ckpt(self) -> None:
        """按配置加载 ESFM/XiChen 预训练权重；缺失时安全回退从零训练。"""
        pretrained = self.config.model.get("pretrained", None)
        if not pretrained:
            return
        mode = pretrained.get("mode", "none")
        path = pretrained.get("path", None)
        if mode in (None, "none"):
            return
        if not path or not os.path.exists(path):
            if self.is_main:
                self.log.warning("Pretrained mode=%s requested but path=%s is missing; training from scratch.", mode, path)
            return
        result = self.model.load_pretrained(
            path=path,
            mode=mode,
            strict=bool(pretrained.get("strict", False)),
            freeze_backbone=bool(pretrained.get("freeze_backbone", False)),
        )
        if self.is_main:
            self.log.info("Loaded pretrained weights from %s with result=%s", path, result)

    def _setup_optimizer_scheduler(self) -> None:
        """构造 AdamW 优化器和 cosine/warmup 学习率调度器。"""
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        opt_kwargs = dict(
            lr=float(self.training_config.get("lr", 3e-4)),
            betas=tuple(self.training_config.get("betas", [0.9, 0.95])),
            weight_decay=float(self.training_config.get("weight_decay", 5e-5)),
        )
        if bool(self.training_config.get("fused_adamw", False)) and self.device_type_or_default() == "cuda":
            opt_kwargs["fused"] = True
        try:
            self.optimizer = torch.optim.AdamW(trainable, **opt_kwargs)
        except TypeError:
            opt_kwargs.pop("fused", None)
            self.optimizer = torch.optim.AdamW(trainable, **opt_kwargs)
        self.scheduler = self._build_scheduler(self.optimizer)

    def _wrap_ddp(self) -> None:
        """多进程训练时用 DDP 包装模型。"""
        if self.world_size > 1:
            self.model = self._wrap_single_ddp(self.model)

    def _load_checkpoint(self) -> None:
        """从 ``last.ckpt`` 恢复模型、优化器、调度器和 AMP 状态。"""
        ckpt_path = os.path.join(self.ckpt_dir, "last.ckpt")
        if not os.path.exists(ckpt_path):
            if self.is_main:
                self.log.warning("resume_ckpt=True but %s does not exist; starting from scratch.", ckpt_path)
            return
        ckpt = torch.load(ckpt_path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if self.scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if self.scaler is not None and ckpt.get("scaler_state_dict") is not None:
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        self.start_epoch = int(ckpt.get("epoch", -1)) + 1
        self.best_loss = float(ckpt.get("best_loss", self.best_loss))
        if self.is_main:
            self.log.info("Resumed retrieval checkpoint %s at epoch=%d", ckpt_path, self.start_epoch)

    def _save_ckpt(self, ckpt_dir, filename, epoch, val_loss, is_best=False) -> None:
        """只在 rank0 保存 checkpoint，避免多 rank 并发写同一文件。"""
        model = self.model.module if hasattr(self.model, "module") else self.model
        ckpt = {
            "epoch": int(epoch),
            "best_loss": float(min(self.best_loss, val_loss)),
            "val_loss": float(val_loss),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
            "scaler_state_dict": self.scaler.state_dict() if self.scaler is not None else None,
            "target_vars": getattr(model, "target_vars", None),
            "pressure_levels": getattr(model, "pressure_levels", None),
        }
        os.makedirs(ckpt_dir, exist_ok=True)
        torch.save(ckpt, os.path.join(ckpt_dir, filename))

    def _autocast_ctx(self):
        """返回当前训练精度对应的 autocast 上下文。"""
        use_amp = bool(self.training_config.get("use_amp", False)) and self.device_type in {"cuda", "npu"}
        if not use_amp or self.precision_type == torch.float32:
            return nullcontext()
        return torch.autocast(device_type=self.device_type, dtype=self.precision_type)

    def _to_device(self, batch: Mapping[str, Any]) -> Dict[str, Any]:
        """把 batch 中的 tensor 异步搬到当前 GPU，元数据保留在 CPU。"""
        out: Dict[str, Any] = {}
        out["observations"] = {k: v.to(self.device, non_blocking=True) for k, v in batch["observations"].items()}
        out["masks"] = {k: v.to(self.device, non_blocking=True) for k, v in batch["masks"].items()}
        out["target"] = batch["target"].to(self.device, non_blocking=True)
        out["target_mask"] = batch["target_mask"].to(self.device, non_blocking=True)
        for key in ("target_time", "obs_counts", "sensor_fields", "sensor_channels", "target_vars", "pressure_levels"):
            if key in batch:
                out[key] = batch[key]
        return out

    def _loss(self, pred: torch.Tensor, target: torch.Tensor, target_mask: torch.Tensor):
        """兼容返回 tensor 或 dict 的 loss_fn。"""
        loss_out = self.loss_fn(pred, target, target_mask)
        if isinstance(loss_out, Mapping):
            return loss_out["loss"], loss_out
        return loss_out, {"loss": loss_out}

    def _metric_tensor(self, value: Any) -> torch.Tensor:
        """把标量或 tensor 统一转换为当前设备上的 float32 tensor。"""
        if torch.is_tensor(value):
            return value.detach().to(device=self.device, dtype=torch.float32)
        return torch.tensor(float(value), device=self.device, dtype=torch.float32)

    def _all_reduce_sum_(self, tensor: torch.Tensor) -> torch.Tensor:
        """在 DDP 中对 tensor 原地求和，单卡时保持原值。"""
        if self.world_size > 1 and dist.is_available() and dist.is_initialized():
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        return tensor

    def _performance_cfg(self) -> Mapping[str, Any]:
        """读取训练性能日志配置；缺省时仍保持轻量、可关闭。"""
        cfg = self.training_config.get("performance", {})
        return cfg if hasattr(cfg, "get") else {}

    def _performance_enabled(self) -> bool:
        """判断是否写 performance.jsonl；只允许 rank0 写文件。"""
        return bool(self._performance_cfg().get("enabled", False)) and self.is_main

    def _performance_dir(self) -> str:
        """返回性能日志目录；默认满足 outputs/logs/performance.jsonl 约定。"""
        cfg = self._performance_cfg()
        return str(cfg.get("output_dir", os.path.join(self.config.paths.get("root_dir", "."), "outputs", "logs")))

    def _sync_for_timing(self) -> None:
        """按需同步 CUDA 以获得更准确分段耗时；默认关闭以免影响吞吐。"""
        cfg = self._performance_cfg()
        if bool(cfg.get("synchronize_timing", False)) and self.device_type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

    def _cuda_memory_stats(self) -> Dict[str, float]:
        """读取当前 CUDA 峰值显存；CPU 环境返回 0 便于 smoke test。"""
        if self.device_type != "cuda" or not torch.cuda.is_available():
            return {
                "max_memory_allocated_gb": 0.0,
                "max_memory_reserved_gb": 0.0,
                "memory_utilization": 0.0,
                "total_memory_gb": 0.0,
            }
        total = float(torch.cuda.get_device_properties(self.device).total_memory)
        allocated = float(torch.cuda.max_memory_allocated(self.device))
        reserved = float(torch.cuda.max_memory_reserved(self.device))
        return {
            "max_memory_allocated_gb": allocated / (1024 ** 3),
            "max_memory_reserved_gb": reserved / (1024 ** 3),
            "memory_utilization": reserved / max(total, 1.0),
            "total_memory_gb": total / (1024 ** 3),
        }

    def _gpu_name(self) -> str:
        """返回日志中的 GPU 名称；无 CUDA 时写 cpu。"""
        if self.device_type == "cuda" and torch.cuda.is_available():
            return torch.cuda.get_device_name(self.device)
        return str(self.device)

    def _append_jsonl(self, filename: str, payload: Mapping[str, Any]) -> None:
        """把一条 JSON 记录追加到 outputs/logs/*.jsonl。"""
        if not self.is_main:
            return
        log_dir = self._performance_dir()
        os.makedirs(log_dir, exist_ok=True)
        path = os.path.join(log_dir, filename)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(payload), ensure_ascii=False, sort_keys=True) + "\n")

    def _log_step_performance(
        self,
        *,
        epoch: int,
        step: int,
        batch_size: int,
        data_time: float,
        forward_time: float,
        backward_time: float,
        optimizer_time: float,
        step_time: float,
        loss_value: float,
        pixels: int,
        nan_or_inf: bool,
    ) -> None:
        """记录单 step 训练吞吐、显存、分段耗时和数值稳定性。"""
        if not self._performance_enabled():
            return
        cfg = self._performance_cfg()
        log_every = int(cfg.get("log_every_n_steps", self.training_config.get("log_every_n_steps", 20)))
        if log_every > 0 and (step % log_every) != 0:
            return
        mem = self._cuda_memory_stats()
        eff_batch = int(batch_size) * max(1, int(self.training_config.get("gradient_accumulation_steps", 1)))
        self._append_jsonl(
            "performance.jsonl",
            {
                "epoch": int(epoch),
                "step": int(step),
                "batch_size": int(batch_size),
                "effective_batch_size": int(eff_batch),
                "precision": str(self.training_config.get("precision", {}).get("type", "fp32") if hasattr(self.training_config.get("precision", {}), "get") else self.training_config.get("precision", "fp32")),
                "max_memory_allocated_gb": mem["max_memory_allocated_gb"],
                "max_memory_reserved_gb": mem["max_memory_reserved_gb"],
                "memory_utilization": mem["memory_utilization"],
                "step_time_sec": float(step_time),
                "samples_per_second": float(batch_size / max(step_time, 1e-12)),
                "tokens_or_pixels_per_second": float(pixels / max(step_time, 1e-12)),
                "data_time_sec": float(data_time),
                "forward_time_sec": float(forward_time),
                "backward_time_sec": float(backward_time),
                "optimizer_time_sec": float(optimizer_time),
                "loss": float(loss_value),
                "nan_or_inf": bool(nan_or_inf),
                "gpu_name": self._gpu_name(),
                "cuda_version": str(torch.version.cuda),
                "torch_version": str(torch.__version__),
            },
        )

    def _loader_effective_len(self, loader: Any, limit: Optional[Any]) -> int:
        """计算当前 epoch 计划执行的 batch 数，用于处理梯度累积尾步。"""
        loader_len = len(loader) if hasattr(loader, "__len__") else 0
        if limit is None:
            return loader_len
        return min(loader_len, int(limit)) if loader_len else int(limit)

    def train_epoch(self, loader, epoch, epochs):
        """执行一个训练 epoch，并在 epoch 末尾做跨 rank 指标和吞吐聚合。"""
        self.model.train()
        if self.device_type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
        accum = max(1, int(self.training_config.get("gradient_accumulation_steps", 1)))
        limit = self.training_config.get("limit_train_batches", None)
        effective_len = self._loader_effective_len(loader, limit)
        max_grad_norm = float(self.training_config.get("max_grad_norm", self.training_config.get("grad_clip_norm", 1.0)))
        metric_sum = torch.zeros(3, device=self.device, dtype=torch.float32)
        batch_count = torch.zeros(1, device=self.device, dtype=torch.float32)
        sample_count = torch.zeros(1, device=self.device, dtype=torch.float32)
        data_time_sum = torch.zeros(1, device=self.device, dtype=torch.float32)
        forward_time_sum = torch.zeros(1, device=self.device, dtype=torch.float32)
        backward_time_sum = torch.zeros(1, device=self.device, dtype=torch.float32)
        optimizer_time_sum = torch.zeros(1, device=self.device, dtype=torch.float32)
        step_time_sum = torch.zeros(1, device=self.device, dtype=torch.float32)
        nan_or_inf_any = torch.zeros(1, device=self.device, dtype=torch.float32)
        epoch_start = time.perf_counter()
        self.optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(loader):
            if limit is not None and step >= int(limit):
                break
            step_start = time.perf_counter()

            data_start = time.perf_counter()
            batch = self._to_device(batch)
            self._sync_for_timing()
            data_time = time.perf_counter() - data_start

            batch_size = int(batch["target"].shape[0])
            pixels = int(batch["target"].numel())

            forward_start = time.perf_counter()
            with self._autocast_ctx():
                pred = self.model(batch)
                loss, loss_dict = self._loss(pred, batch["target"], batch["target_mask"])
                scaled_loss = loss / accum
            self._sync_for_timing()
            forward_time = time.perf_counter() - forward_start

            backward_start = time.perf_counter()
            if self.scaler is not None:
                self.scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            self._sync_for_timing()
            backward_time = time.perf_counter() - backward_start

            optimizer_time = 0.0
            is_accum_step = ((step + 1) % accum == 0)
            is_last_step = effective_len > 0 and (step + 1) >= effective_len
            if is_accum_step or is_last_step:
                opt_start = time.perf_counter()
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                if max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
                if self.scaler is not None:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                self._sync_for_timing()
                optimizer_time = time.perf_counter() - opt_start

            detached_loss = loss.detach()
            loss_bad = (not torch.isfinite(detached_loss).all().item())
            if loss_bad:
                nan_or_inf_any.fill_(1.0)

            metric_sum += torch.stack([
                self._metric_tensor(loss),
                self._metric_tensor(loss_dict.get("temperature_loss", 0.0)),
                self._metric_tensor(loss_dict.get("humidity_loss", 0.0)),
            ])
            batch_count += 1.0
            sample_count += float(batch_size)
            step_time = time.perf_counter() - step_start
            data_time_sum += float(data_time)
            forward_time_sum += float(forward_time)
            backward_time_sum += float(backward_time)
            optimizer_time_sum += float(optimizer_time)
            step_time_sum += float(step_time)

            self._log_step_performance(
                epoch=epoch,
                step=step,
                batch_size=batch_size,
                data_time=data_time,
                forward_time=forward_time,
                backward_time=backward_time,
                optimizer_time=optimizer_time,
                step_time=step_time,
                loss_value=float(detached_loss.float().item()) if torch.isfinite(detached_loss).all() else float("nan"),
                pixels=pixels,
                nan_or_inf=loss_bad,
            )

        metric_sum = self._all_reduce_sum_(metric_sum)
        batch_count = self._all_reduce_sum_(batch_count).clamp_min(1.0)
        sample_count = self._all_reduce_sum_(sample_count).clamp_min(1.0)
        data_time_sum = self._all_reduce_sum_(data_time_sum)
        forward_time_sum = self._all_reduce_sum_(forward_time_sum)
        backward_time_sum = self._all_reduce_sum_(backward_time_sum)
        optimizer_time_sum = self._all_reduce_sum_(optimizer_time_sum)
        step_time_sum = self._all_reduce_sum_(step_time_sum).clamp_min(1e-12)
        nan_or_inf_any = self._all_reduce_sum_(nan_or_inf_any)
        metric_avg = metric_sum / batch_count
        wall_time = max(time.perf_counter() - epoch_start, 1e-12)
        train_out = {
            "train/loss": float(metric_avg[0].item()),
            "train/temperature_loss": float(metric_avg[1].item()),
            "train/humidity_loss": float(metric_avg[2].item()),
            "train/samples_per_second": float(sample_count.item() / wall_time),
            "train/step_time_sec": float((step_time_sum / batch_count).item()),
            "train/data_time_sec": float((data_time_sum / batch_count).item()),
            "train/forward_time_sec": float((forward_time_sum / batch_count).item()),
            "train/backward_time_sec": float((backward_time_sum / batch_count).item()),
            "train/optimizer_time_sec": float((optimizer_time_sum / batch_count).item()),
            "train/nan_or_inf": float((nan_or_inf_any > 0).item()),
        }
        self._last_train_metrics = train_out
        return train_out

    @torch.no_grad()
    def validate(self, loader, epoch, epochs):
        """执行验证 epoch，并把 loss/metrics 在所有 rank 上求全局平均。"""
        self.model.eval()
        limit = self.training_config.get("limit_val_batches", None)
        pressure_levels = self.config.model.get(
            "pressure_levels",
            [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000],
        )
        loss_sum = torch.zeros(3, device=self.device, dtype=torch.float32)
        metric_sums: Dict[str, torch.Tensor] = {}
        batch_count = torch.zeros(1, device=self.device, dtype=torch.float32)

        for step, batch in enumerate(loader):
            if limit is not None and step >= int(limit):
                break
            batch = self._to_device(batch)
            with self._autocast_ctx():
                pred = self.model(batch)
                loss, loss_dict = self._loss(pred, batch["target"], batch["target_mask"])
            metrics = compute_retrieval_metrics(
                pred.float(),
                batch["target"].float(),
                batch["target_mask"].float(),
                pressure_levels=pressure_levels,
            )
            loss_sum += torch.stack([
                self._metric_tensor(loss),
                self._metric_tensor(loss_dict.get("temperature_loss", 0.0)),
                self._metric_tensor(loss_dict.get("humidity_loss", 0.0)),
            ])
            for key, value in metrics.items():
                metric_sums[key] = metric_sums.get(key, torch.zeros((), device=self.device, dtype=torch.float32)) + self._metric_tensor(value)
            batch_count += 1.0

        loss_sum = self._all_reduce_sum_(loss_sum)
        batch_count = self._all_reduce_sum_(batch_count)
        for key in list(metric_sums.keys()):
            metric_sums[key] = self._all_reduce_sum_(metric_sums[key])
        if float(batch_count.item()) <= 0:
            return {"val/loss": float("inf")}
        denom = batch_count.clamp_min(1.0)
        loss_avg = loss_sum / denom
        out = {
            "val/loss": float(loss_avg[0].item()),
            "val/temperature_loss": float(loss_avg[1].item()),
            "val/humidity_loss": float(loss_avg[2].item()),
        }
        out.update({f"val/{k}": float((v / denom).item()) for k, v in metric_sums.items()})
        self._append_metrics_csv(epoch, out)
        if self.is_main:
            mem = self._cuda_memory_stats()
            train_metrics = getattr(self, "_last_train_metrics", {})
            epoch_record = {
                "epoch": int(epoch),
                "lr": float(self._current_lr()),
                "epoch_wall_time_sec": float(train_metrics.get("train/step_time_sec", 0.0)) * float(batch_count.item()),
                "precision": str(self.training_config.get("precision", {}).get("type", "fp32") if hasattr(self.training_config.get("precision", {}), "get") else self.training_config.get("precision", "fp32")),
                "gpu_name": self._gpu_name(),
                "cuda_version": str(torch.version.cuda),
                "torch_version": str(torch.__version__),
                "amp_fallback": False,
                "oom_fallback": False,
                "nan_or_inf": bool(float(train_metrics.get("train/nan_or_inf", 0.0)) > 0.0),
                **mem,
                **{k.replace("/", "_"): v for k, v in train_metrics.items()},
                **{k.replace("/", "_"): v for k, v in out.items()},
            }
            self._append_jsonl("epoch_metrics.jsonl", epoch_record)
        return out

    def _append_metrics_csv(self, epoch: int, metrics: Mapping[str, float]) -> None:
        """把验证指标追加到 ``logs/metrics.csv``，只允许 rank0 写文件。"""
        if not self.is_main:
            return
        root_dir = self.config.paths.get("root_dir", ".")
        log_dir = os.path.join(root_dir, "logs")
        os.makedirs(log_dir, exist_ok=True)
        path = os.path.join(log_dir, "metrics.csv")
        row = {"epoch": int(epoch), **{k.replace("/", "_"): float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and math.isfinite(float(v))}}
        exists = os.path.exists(path)
        old_fields = []
        if exists:
            with open(path, "r", newline="") as f:
                reader = csv.reader(f)
                try:
                    old_fields = next(reader)
                except StopIteration:
                    old_fields = []
        fields = list(dict.fromkeys(old_fields + list(row.keys()))) if old_fields else list(row.keys())
        rows = []
        if exists and old_fields and fields != old_fields:
            with open(path, "r", newline="") as f:
                rows = list(csv.DictReader(f))
        with open(path, "w" if rows else "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            if not exists or rows:
                writer.writeheader()
            for old in rows:
                writer.writerow(old)
            writer.writerow(row)
