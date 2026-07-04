# -*- coding: utf-8 -*-
"""H100 单卡自动调参脚本的公共工具。"""
from __future__ import annotations

import csv
import importlib
import itertools
import json
import math
import os
import random
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _hydra_resolver(key: str) -> str:
    """在非 Hydra 脚本中解析常见 ${hydra:...} 插值。"""
    if key in {"runtime.cwd", "runtime.output_dir"}:
        return str(PROJECT_ROOT)
    return str(PROJECT_ROOT)


try:
    OmegaConf.register_new_resolver("hydra", _hydra_resolver, replace=True)
except TypeError:
    OmegaConf.register_resolver("hydra", _hydra_resolver)


def load_config(path: str | Path) -> DictConfig:
    """加载 YAML 配置；支持 Hydra defaults 的轻量递归合并。"""
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    cfg = OmegaConf.load(path)
    defaults = list(cfg.get("defaults", [])) if isinstance(cfg, DictConfig) else []
    merged = OmegaConf.create({})
    config_root = PROJECT_ROOT / "configs"
    for item in defaults:
        if isinstance(item, str):
            if item == "_self_":
                continue
            continue
        if isinstance(item, Mapping):
            for group, name in item.items():
                if str(group).startswith("_"):
                    continue
                sub_path = config_root / str(group) / str(name)
                if sub_path.exists():
                    sub_cfg = load_config(sub_path)
                    # Hydra default groups such as ``model: retrieval/foo.yaml`` are
                    # mounted under the group key in the composed config.
                    merged = OmegaConf.merge(merged, OmegaConf.create({str(group): sub_cfg}))
    cfg_no_defaults = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    if "defaults" in cfg_no_defaults:
        del cfg_no_defaults["defaults"]
    return OmegaConf.merge(merged, cfg_no_defaults)


def save_yaml(path: str | Path, cfg: Any) -> None:
    """保存 YAML，并自动创建父目录。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config=OmegaConf.create(cfg), f=str(path))


def to_plain(obj: Any) -> Any:
    """把 OmegaConf 容器转换成普通 Python 对象。"""
    if isinstance(obj, (DictConfig,)):
        return OmegaConf.to_container(obj, resolve=True)
    return obj


def get_nested(cfg: Any, dotted: str, default: Any = None) -> Any:
    """读取 a.b.c 形式的嵌套配置。"""
    node = cfg
    for part in dotted.split("."):
        if isinstance(node, Mapping) or hasattr(node, "get"):
            node = node.get(part, default)
        else:
            return default
    return node


def set_nested(cfg: MutableMapping[str, Any], dotted: str, value: Any) -> None:
    """写入 a.b.c 形式的嵌套配置。"""
    node: MutableMapping[str, Any] = cfg
    parts = dotted.split(".")
    for part in parts[:-1]:
        child = node.get(part)
        if not isinstance(child, MutableMapping):
            child = {}
            node[part] = child
        node = child
    node[parts[-1]] = value


def instantiate_from_config(cfg: Any, **extra_kwargs: Any) -> Any:
    """按照 `_target_` 字段实例化对象，避免调参脚本强依赖 Hydra。"""
    plain = dict(to_plain(cfg) or {})
    target = plain.pop("_target_", None)
    if not target:
        raise ValueError("Config node does not contain _target_.")
    plain = {k: v for k, v in plain.items() if not str(k).startswith("_")}
    plain.update(extra_kwargs)
    module_name, class_name = str(target).rsplit(".", 1)
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)
    return cls(**plain)


class TinyRetrievalModel(torch.nn.Module):
    """调参脚本 dry-run 使用的极小模型，验证 AMP/日志/推荐逻辑。"""

    def __init__(self, sensors: Sequence[str], output_grid: Sequence[int], hidden: int = 8) -> None:
        super().__init__()
        self.sensors = list(sensors)
        self.output_grid = (int(output_grid[0]), int(output_grid[1]))
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(1, int(hidden), kernel_size=3, padding=1),
            torch.nn.GELU(),
            torch.nn.Conv2d(int(hidden), 26, kernel_size=1),
        )

    def forward(self, batch: Mapping[str, Any]) -> torch.Tensor:
        xs = []
        for sensor in self.sensors:
            value = batch["observations"][sensor]
            mask = batch["masks"][sensor]
            xs.append((value * mask).mean(dim=(1, 2)).unsqueeze(1))
        x = torch.stack(xs, dim=0).mean(dim=0)
        out = self.net(x)
        if out.shape[-2:] != self.output_grid:
            out = torch.nn.functional.interpolate(out, size=self.output_grid, mode="bilinear", align_corners=False)
        return out


class SyntheticRetrievalDataset(Dataset):
    """无需 /public02 的合成 retrieval 数据，用于 smoke/dry-run。"""

    def __init__(
        self,
        length: int = 16,
        sensors: Sequence[str] = ("atms", "amsua", "mhs", "hrs4", "gdas_prebufr"),
        time_steps: int = 1,
        channels: int = 1,
        height: int = 8,
        width: int = 8,
        seed: int = 1024,
    ) -> None:
        self.length = int(length)
        self.sensors = list(sensors)
        self.time_steps = int(time_steps)
        self.channels = int(channels)
        self.height = int(height)
        self.width = int(width)
        self.seed = int(seed)
        self.pressure_levels = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
        self.target_vars = [f"t-{p}" for p in self.pressure_levels] + [f"q-{p}" for p in self.pressure_levels]

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        gen = torch.Generator().manual_seed(self.seed + int(idx))
        observations: Dict[str, torch.Tensor] = {}
        masks: Dict[str, torch.Tensor] = {}
        obs_counts: Dict[str, torch.Tensor] = {}
        for sensor in self.sensors:
            x = torch.randn(self.time_steps, self.channels, self.height, self.width, generator=gen)
            m = (torch.rand(self.time_steps, self.channels, self.height, self.width, generator=gen) > 0.1).float()
            observations[sensor] = x * m
            masks[sensor] = m
            obs_counts[sensor] = m.sum()
        target = torch.randn(26, self.height, self.width, generator=gen)
        target_mask = torch.ones_like(target)
        return {
            "observations": observations,
            "masks": masks,
            "target": target,
            "target_mask": target_mask,
            "target_time": f"synthetic-{idx}",
            "obs_counts": obs_counts,
            "sensor_fields": {s: ["synthetic"] for s in self.sensors},
            "sensor_channels": {s: self.channels for s in self.sensors},
            "target_vars": self.target_vars,
            "pressure_levels": self.pressure_levels,
        }


def retrieval_collate(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """合成数据 collate，输出格式匹配真实 RetrievalNpyDataset。"""
    sensors = list(batch[0]["observations"].keys())
    return {
        "observations": {s: torch.stack([b["observations"][s] for b in batch]) for s in sensors},
        "masks": {s: torch.stack([b["masks"][s] for b in batch]) for s in sensors},
        "target": torch.stack([b["target"] for b in batch]),
        "target_mask": torch.stack([b["target_mask"] for b in batch]),
        "target_time": [b["target_time"] for b in batch],
        "obs_counts": {s: torch.stack([b["obs_counts"][s] for b in batch]) for s in sensors},
        "sensor_fields": batch[0]["sensor_fields"],
        "sensor_channels": batch[0]["sensor_channels"],
        "target_vars": batch[0]["target_vars"],
        "pressure_levels": batch[0]["pressure_levels"],
    }


def build_synthetic_loader(
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    prefetch_factor: int,
    persistent_workers: bool,
    length: int,
    height: int,
    width: int,
    time_steps: int,
    channels: int,
) -> DataLoader:
    """构造合成 DataLoader。"""
    dataset = SyntheticRetrievalDataset(length=length, height=height, width=width, time_steps=time_steps, channels=channels)
    kwargs: Dict[str, Any] = {
        "dataset": dataset,
        "batch_size": int(batch_size),
        "shuffle": True,
        "drop_last": True,
        "num_workers": int(num_workers),
        "pin_memory": bool(pin_memory),
        "collate_fn": retrieval_collate,
    }
    if int(num_workers) > 0:
        kwargs["prefetch_factor"] = int(prefetch_factor)
        kwargs["persistent_workers"] = bool(persistent_workers)
    return DataLoader(**kwargs)


def move_batch_to_device(batch: Mapping[str, Any], device: torch.device) -> Dict[str, Any]:
    """把 retrieval batch 异步搬到单张 GPU。"""
    return {
        "observations": {k: v.to(device, non_blocking=True) for k, v in batch["observations"].items()},
        "masks": {k: v.to(device, non_blocking=True) for k, v in batch["masks"].items()},
        "target": batch["target"].to(device, non_blocking=True),
        "target_mask": batch["target_mask"].to(device, non_blocking=True),
    }


def autocast_context(device_type: str, precision: str):
    """返回指定精度的 autocast 上下文。"""
    precision = str(precision).lower()
    if device_type != "cuda" or precision == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if precision in {"bf16", "bfloat16"} else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def maybe_channels_last(model: torch.nn.Module, enabled: bool) -> torch.nn.Module:
    """对 Conv/UNet 类参数启用 channels_last；失败时回退原布局。"""
    if not enabled:
        return model
    try:
        return model.to(memory_format=torch.channels_last)
    except Exception:
        return model


def maybe_compile(model: torch.nn.Module, enabled: bool, mode: str) -> Tuple[torch.nn.Module, Optional[str]]:
    """尝试 torch.compile，失败时回退 eager 并返回原因。"""
    if not enabled or not hasattr(torch, "compile"):
        return model, None if not enabled else "torch.compile unavailable"
    try:
        return torch.compile(model, mode=mode, fullgraph=False, dynamic=False), None
    except Exception as exc:
        return model, str(exc)


def gpu_memory_stats(device: torch.device) -> Dict[str, float]:
    """读取 CUDA 峰值显存统计。"""
    if device.type != "cuda" or not torch.cuda.is_available():
        return {"max_memory_allocated_gb": 0.0, "max_memory_reserved_gb": 0.0, "memory_utilization": 0.0, "free_memory_gb": 0.0, "total_memory_gb": 0.0}
    props = torch.cuda.get_device_properties(device)
    total = float(props.total_memory)
    allocated = float(torch.cuda.max_memory_allocated(device))
    reserved = float(torch.cuda.max_memory_reserved(device))
    free = max(total - reserved, 0.0)
    return {
        "max_memory_allocated_gb": allocated / (1024 ** 3),
        "max_memory_reserved_gb": reserved / (1024 ** 3),
        "memory_utilization": reserved / max(total, 1.0),
        "free_memory_gb": free / (1024 ** 3),
        "total_memory_gb": total / (1024 ** 3),
    }


def query_gpu_utilization(device: torch.device) -> Optional[float]:
    """用 nvidia-smi 查询当前 GPU utilization；失败时返回 None。"""
    if device.type != "cuda":
        return None
    try:
        index = device.index or 0
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={index}", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return float(out.strip().splitlines()[0])
    except Exception:
        return None


def write_rows_csv(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """保存 sweep CSV。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: str | Path, obj: Any) -> None:
    """保存 JSON。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def write_jsonl(path: str | Path, row: Mapping[str, Any]) -> None:
    """追加 JSONL 记录。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n")


def percentile(values: Sequence[float], q: float) -> float:
    """无 numpy 依赖的百分位数。"""
    values = sorted(float(v) for v in values)
    if not values:
        return float("nan")
    pos = (len(values) - 1) * float(q)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return values[lo]
    return values[lo] * (hi - pos) + values[hi] * (pos - lo)


def generate_quasi_random_candidates(cfg: DictConfig, default_batch: int) -> List[Dict[str, Any]]:
    """生成批量/精度/DataLoader/compile 的准随机候选。"""
    tune = cfg.get("tuning", {})
    seed = int(tune.get("seed", 1024))
    rng = random.Random(seed)
    batch_sizes = list(tune.get("batch_size_candidates", [1, 2, 4, 8, 16, 32]))
    if default_batch not in batch_sizes:
        batch_sizes.insert(0, default_batch)
    patch_sizes = list(tune.get("patch_size_candidates", [get_nested(cfg, "model.patch_size", 4)]))
    num_workers = list(tune.get("num_workers_candidates", [get_nested(cfg, "datamodule.num_workers", 8)]))
    prefetch = list(tune.get("prefetch_factor_candidates", [get_nested(cfg, "datamodule.prefetch_factor", 4)]))
    pin_memory = list(tune.get("pin_memory_candidates", [True]))
    persistent = list(tune.get("persistent_workers_candidates", [True]))
    precisions = list(tune.get("precision_candidates", ["bf16", "fp16", "fp32"]))
    channels_last = list(tune.get("channels_last_candidates", [True, False]))
    compiles = list(tune.get("compile_candidates", [False, True]))
    combos = [
        {
            "batch_size": int(b),
            "patch_size": int(p),
            "num_workers": int(nw),
            "prefetch_factor": int(pf),
            "pin_memory": bool(pm),
            "persistent_workers": bool(pw),
            "precision": str(pr),
            "channels_last": bool(cl),
            "compile": bool(co),
        }
        for b, p, nw, pf, pm, pw, pr, cl, co in itertools.product(batch_sizes, patch_sizes, num_workers, prefetch, pin_memory, persistent, precisions, channels_last, compiles)
    ]
    default_combo = {
        "batch_size": int(default_batch),
        "patch_size": int(get_nested(cfg, "model.patch_size", 4)),
        "num_workers": int(get_nested(cfg, "datamodule.num_workers", 8)),
        "prefetch_factor": int(get_nested(cfg, "datamodule.prefetch_factor", 4)),
        "pin_memory": True,
        "persistent_workers": True,
        "precision": str(get_nested(cfg, "precision.amp_dtype", "bf16")),
        "channels_last": bool(get_nested(cfg, "precision.channels_last", True)),
        "compile": bool(get_nested(cfg, "precision.compile", False)),
    }
    rng.shuffle(combos)
    combos.insert(0, default_combo)
    # 去重并按 max_trials 截断。
    seen = set()
    unique: List[Dict[str, Any]] = []
    for c in combos:
        key = tuple(sorted(c.items()))
        if key in seen:
            continue
        seen.add(key)
        unique.append(c)
    return unique[: int(tune.get("max_trials", 72))]


def select_recommended(rows: Sequence[Mapping[str, Any]], max_util: float, min_free_gb: float) -> Optional[Dict[str, Any]]:
    """按吞吐优先、稳定性和显存约束选择推荐候选。"""
    valid = []
    for row in rows:
        if bool(row.get("oom", False)) or bool(row.get("nan_or_inf", False)):
            continue
        if float(row.get("memory_utilization", 0.0)) > float(max_util):
            continue
        if float(row.get("free_memory_gb", min_free_gb)) < float(min_free_gb):
            continue
        valid.append(dict(row))
    if not valid:
        return None
    best_sps = max(float(r.get("samples_per_second", 0.0)) for r in valid)
    near = [r for r in valid if float(r.get("samples_per_second", 0.0)) >= 0.98 * best_sps]
    near.sort(key=lambda r: (float(r.get("samples_per_second", 0.0)), -float(r.get("max_memory_reserved_gb", 0.0)), -int(r.get("batch_size", 1))), reverse=True)
    # 在接近最高吞吐的候选里优先选更小 reserved、更小 batch，以降低后续 LR sweep 风险。
    near.sort(key=lambda r: (-float(r.get("samples_per_second", 0.0)), float(r.get("max_memory_reserved_gb", 0.0)), int(r.get("batch_size", 1))))
    return near[0]
