#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate mean/std for ERA5 13-level T/Q retrieval targets.

Supports both ERA5 layouts:
  1) YYYY/YYYY-MM-DD/HH:MM:SS.npy
  2) YYYY/YYYY-MM-DD/HH:MM:SS-t-1000.npy, one file per variable/level
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datamodules.retrieval.esfm_retrieval_dataset import (  # noqa: E402
    DEFAULT_ERA5_VARS,
    TARGET_VARS,
    discover_era5_target_times,
    find_era5_file,
    load_era5_target_array,
)


def parse_vars(text: Optional[str]) -> List[str]:
    if not text:
        return DEFAULT_ERA5_VARS
    path = Path(text)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return [x.strip() for x in text.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--era5_dir", required=True)
    parser.add_argument("--scale_dir", required=True)
    parser.add_argument("--start_year", type=int, default=2016)
    parser.add_argument("--end_year", type=int, default=2023)
    parser.add_argument("--dt_hours", type=int, default=6)
    parser.add_argument("--grid_shape", nargs=2, type=int, default=[181, 360])
    parser.add_argument("--era5_vars", default=None, help="Comma-separated list or JSON file. Defaults to XiChen 69-channel order.")
    parser.add_argument("--max_files", type=int, default=None)
    args = parser.parse_args()

    era5_vars = parse_vars(args.era5_vars)
    grid_shape = tuple(args.grid_shape)

    n = 0
    sum_ = np.zeros(len(TARGET_VARS), dtype=np.float64)
    sumsq = np.zeros(len(TARGET_VARS), dtype=np.float64)
    count = np.zeros(len(TARGET_VARS), dtype=np.float64)

    def accumulate_time(t: datetime) -> bool:
        nonlocal n, sum_, sumsq, count
        target = load_era5_target_array(
            args.era5_dir,
            t,
            TARGET_VARS,
            grid_shape=grid_shape,
            era5_vars=era5_vars,
        )
        valid = np.isfinite(target)
        vals = np.where(valid, target, 0.0).astype(np.float64)
        sum_ += vals.reshape(len(TARGET_VARS), -1).sum(axis=1)
        sumsq += (vals * vals).reshape(len(TARGET_VARS), -1).sum(axis=1)
        count += valid.reshape(len(TARGET_VARS), -1).sum(axis=1)
        n += 1
        return args.max_files is not None and n >= args.max_files

    t = datetime(args.start_year, 1, 1)
    end = datetime(args.end_year, 1, 1)
    while t < end:
        if find_era5_file(args.era5_dir, t, TARGET_VARS) is not None:
            if accumulate_time(t):
                break
        t += timedelta(hours=args.dt_hours)

    if n == 0:
        # Fallback for variable-wise trees whose timestamps are not on the configured
        # dt_hours grid.
        for t in discover_era5_target_times(args.era5_dir, args.start_year, args.end_year, TARGET_VARS, debug_limit=args.max_files):
            if accumulate_time(t):
                break

    if n == 0:
        raise RuntimeError(
            f"No complete ERA5 T/Q target times found under {args.era5_dir} for requested range. "
            f"Expected files like YYYY/YYYY-MM-DD/HH:MM:SS-t-1000.npy."
        )
    mean = sum_ / np.maximum(count, 1.0)
    var = sumsq / np.maximum(count, 1.0) - mean * mean
    std = np.sqrt(np.maximum(var, 1e-12))

    scale_dir = Path(args.scale_dir)
    scale_dir.mkdir(parents=True, exist_ok=True)
    np.save(scale_dir / "retrieval_tq13_mean.npy", mean.astype(np.float32))
    np.save(scale_dir / "retrieval_tq13_std.npy", std.astype(np.float32))
    np.savez(scale_dir / "normalize_mean.npz", **{v: mean[i].astype(np.float32) for i, v in enumerate(TARGET_VARS)})
    np.savez(scale_dir / "normalize_std.npz", **{v: std[i].astype(np.float32) for i, v in enumerate(TARGET_VARS)})
    meta = {"target_vars": TARGET_VARS, "files_used": n, "start_year": args.start_year, "end_year": args.end_year, "dt_hours": args.dt_hours}
    (scale_dir / "retrieval_tq13_stats.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved T/Q mean/std for {n} target times to {scale_dir}")


if __name__ == "__main__":
    main()
