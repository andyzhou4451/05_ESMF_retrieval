# -*- coding: utf-8 -*-
"""H100 单卡调参与日志工具的轻量单元测试。"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from h100_tuning_common import load_config, select_recommended


def test_h100_config_loads() -> None:
    cfg = load_config(PROJECT_ROOT / "configs/train_h100_80gb_single_gpu.yaml")
    assert cfg.hardware.single_gpu is True
    assert cfg.training.distributed is False
    assert cfg.datamodule._target_.endswith("ESFMRetrievalDataModule")
    assert cfg.model.output_channels == 26


def test_recommended_selector_avoids_oom_and_nan() -> None:
    rows = [
        {"batch_size": 1, "samples_per_second": 10.0, "memory_utilization": 0.2, "free_memory_gb": 60.0, "oom": False, "nan_or_inf": False},
        {"batch_size": 8, "samples_per_second": 50.0, "memory_utilization": 0.95, "free_memory_gb": 2.0, "oom": False, "nan_or_inf": False},
        {"batch_size": 4, "samples_per_second": 40.0, "memory_utilization": 0.7, "free_memory_gb": 20.0, "oom": False, "nan_or_inf": True},
    ]
    rec = select_recommended(rows, max_util=0.94, min_free_gb=4.0)
    assert rec is not None
    assert rec["batch_size"] == 1


def test_smoke_script_outputs_jsonl(tmp_path: Path) -> None:
    out_dir = tmp_path / "logs"
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts/smoke_test_h100_config.py"),
        "--config",
        str(PROJECT_ROOT / "configs/train_h100_80gb_single_gpu.yaml"),
        "--device",
        "cpu",
        "--dry-run",
        "--max_steps",
        "1",
        "--output-dir",
        str(out_dir),
    ]
    subprocess.check_call(cmd, cwd=str(PROJECT_ROOT))
    perf = out_dir / "performance.jsonl"
    metrics = out_dir / "epoch_metrics.jsonl"
    rec = out_dir / "recommended_config.yaml"
    assert perf.exists()
    assert metrics.exists()
    assert rec.exists()
    first = json.loads(perf.read_text(encoding="utf-8").splitlines()[0])
    for key in ["batch_size", "precision", "max_memory_reserved_gb", "step_time_sec", "samples_per_second", "data_time_sec", "forward_time_sec", "backward_time_sec"]:
        assert key in first
