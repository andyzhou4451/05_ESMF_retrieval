#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""兼容 `python train.py --config ... --device cuda:0` 的单卡训练入口。"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="XiChen single-GPU training wrapper")
    parser.add_argument("--config", default="configs/train_h100_80gb_single_gpu.yaml", help="Config YAML under configs/.")
    parser.add_argument("--device", default="cuda:0", help="Single GPU device such as cuda:0.")
    parser.add_argument("overrides", nargs=argparse.REMAINDER, help="Optional Hydra overrides after --.")
    return parser.parse_args()


def config_name(config_path: str) -> str:
    """把任意 YAML 配置转换为 Hydra 可读取的 --config-name。"""
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = path.resolve()
    if not path.exists():
        raise SystemExit(f"Config file not found: {path}")
    configs_dir = (PROJECT_ROOT / "configs").resolve()
    try:
        rel = path.relative_to(configs_dir)
        return str(rel)
    except ValueError:
        runtime_dir = configs_dir / "_runtime_external"
        runtime_dir.mkdir(parents=True, exist_ok=True)
        target = runtime_dir / path.name
        shutil.copyfile(path, target)
        return str(target.relative_to(configs_dir))


def main() -> int:
    args = parse_args()
    device = str(args.device)
    overrides = [item for item in args.overrides if item != "--"]
    if device.startswith("cuda:"):
        index = device.split(":", 1)[1]
        if index.isdigit():
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", index)
            # 经过 CUDA_VISIBLE_DEVICES 过滤后，进程内部仍使用 cuda:0。
            device_override = "cuda:0"
        else:
            device_override = device
    else:
        device_override = device
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "main.py"),
        f"--config-name={config_name(args.config)}",
        f"hardware.device={device_override}",
        "hardware.single_gpu=true",
        "hardware.distributed=false",
        "training.single_gpu=true",
        "training.distributed=false",
        "training.device=cuda" if device_override.startswith("cuda") else f"training.device={device_override}",
        *overrides,
    ]
    return subprocess.call(cmd, cwd=str(PROJECT_ROOT), env=os.environ.copy())


if __name__ == "__main__":
    raise SystemExit(main())
