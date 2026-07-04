#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Check observation/ERA5 files for the ESFM-style XiChen retrieval task."""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datamodules.retrieval.esfm_retrieval_dataset import (  # noqa: E402
    DEFAULT_ERA5_VARS,
    TARGET_VARS,
    canonical_sensor,
    coerce_chw,
    data_to_chw,
    discover_era5_target_times,
    find_era5_file,
    find_obs_file,
    find_sensor_root,
    infer_datetime_from_path,
    load_era5_target_array,
    load_schema_fields,
    safe_np_load,
)


def pct(x: float) -> str:
    return f"{100.0 * x:.2f}%"


def sample_files(root: Path, max_files: int = 5) -> List[Path]:
    patterns = ["*brightness_temperature_value.npy", "*obs_value.npy", "*.npz", "*.npy"]
    out: List[Path] = []
    seen = set()
    for pattern in patterns:
        for path in sorted(root.rglob(pattern)):
            if path not in seen:
                seen.add(path)
                out.append(path)
            if len(out) >= max_files:
                return out
    return out


def file_count(root: Optional[Path]) -> int:
    if root is None or not root.exists():
        return 0
    return sum(1 for _ in root.rglob("*.npy")) + sum(1 for _ in root.rglob("*.npz"))


def summarize_sensor(obs_dir: Path, sensor_name: str, grid_shape=(181, 360), max_samples: int = 5) -> Dict[str, Any]:
    sensor = canonical_sensor(sensor_name)
    root = find_sensor_root(obs_dir, sensor)
    summary: Dict[str, Any] = {"sensor": sensor, "root": str(root) if root else None, "file_count": 0}
    if root is None:
        summary["error"] = "sensor directory not found"
        return summary
    summary["file_count"] = file_count(root)
    fields = load_schema_fields(root, sensor)
    summary["schema_fields"] = fields
    shapes = []
    channels = []
    missing = []
    lat_range = [None, None]
    lon_range = [None, None]
    times = []
    dict_keys = Counter()
    gdas_pressure_range = [None, None]
    gdas_height_range = [None, None]
    gdas_var_types = Counter()

    for path in sample_files(root, max_samples):
        t = infer_datetime_from_path(path)
        if t:
            times.append(t.isoformat())
        try:
            data = safe_np_load(path)
            if isinstance(data, dict):
                dict_keys.update(map(str, data.keys()))
                for lat_key in ("lat", "latitude", "obs_latitude"):
                    if lat_key in data:
                        lat = np.asarray(data[lat_key], dtype=float)
                        if lat.size:
                            lat_range[0] = float(np.nanmin(lat)) if lat_range[0] is None else min(lat_range[0], float(np.nanmin(lat)))
                            lat_range[1] = float(np.nanmax(lat)) if lat_range[1] is None else max(lat_range[1], float(np.nanmax(lat)))
                for lon_key in ("lon", "longitude", "obs_longitude"):
                    if lon_key in data:
                        lon = np.asarray(data[lon_key], dtype=float)
                        if lon.size:
                            lon_range[0] = float(np.nanmin(lon)) if lon_range[0] is None else min(lon_range[0], float(np.nanmin(lon)))
                            lon_range[1] = float(np.nanmax(lon)) if lon_range[1] is None else max(lon_range[1], float(np.nanmax(lon)))
                for p_key in ("pressure", "pressure_hpa", "plev", "obs_pressure"):
                    if p_key in data:
                        p = np.asarray(data[p_key], dtype=float)
                        if p.size:
                            gdas_pressure_range[0] = float(np.nanmin(p)) if gdas_pressure_range[0] is None else min(gdas_pressure_range[0], float(np.nanmin(p)))
                            gdas_pressure_range[1] = float(np.nanmax(p)) if gdas_pressure_range[1] is None else max(gdas_pressure_range[1], float(np.nanmax(p)))
                for h_key in ("height", "height_m", "obs_height"):
                    if h_key in data:
                        h = np.asarray(data[h_key], dtype=float)
                        if h.size:
                            gdas_height_range[0] = float(np.nanmin(h)) if gdas_height_range[0] is None else min(gdas_height_range[0], float(np.nanmin(h)))
                            gdas_height_range[1] = float(np.nanmax(h)) if gdas_height_range[1] is None else max(gdas_height_range[1], float(np.nanmax(h)))
                for v_key in ("variable", "variable_type", "var", "type"):
                    if v_key in data:
                        vals = np.asarray(data[v_key]).reshape(-1)
                        gdas_var_types.update(map(str, vals[:10000]))
            arr, mask, actual_fields = data_to_chw(data, grid_shape)
            shapes.append(list(arr.shape))
            channels.append(int(arr.shape[0]))
            missing.append(float(1.0 - np.mean(mask > 0)))
            if actual_fields:
                fields = actual_fields
        except Exception as exc:
            shapes.append(f"ERROR:{type(exc).__name__}:{exc}")

    summary.update({
        "sample_times": {"min": min(times) if times else None, "max": max(times) if times else None},
        "sample_shapes": shapes,
        "sample_channels": channels,
        "available_fields_or_keys": fields if fields else list(dict_keys.keys()),
        "sample_missing_ratio": pct(float(np.mean(missing))) if missing else None,
        "lat_range": lat_range,
        "lon_range": lon_range,
    })
    if sensor == "gdas_prebufr":
        summary["gdas_variable_type_top20"] = dict(gdas_var_types.most_common(20))
        summary["gdas_pressure_range"] = gdas_pressure_range
        summary["gdas_height_range"] = gdas_height_range
    return summary


def iter_era5_files(era5_dir: Path, max_files: Optional[int] = None) -> Iterable[Path]:
    count = 0
    for path in sorted(era5_dir.rglob("*.npy")):
        yield path
        count += 1
        if max_files is not None and count >= max_files:
            return


def summarize_era5(era5_dir: Path, grid_shape=(181, 360), max_samples=5) -> Dict[str, Any]:
    files = list(iter_era5_files(era5_dir, max_files=max_samples))
    count = sum(1 for _ in era5_dir.rglob("*.npy")) if era5_dir.exists() else 0
    shapes = []
    sample_times = []
    for path in files:
        try:
            arr = coerce_chw(safe_np_load(path), grid_shape)
            shapes.append(list(arr.shape))
        except Exception as exc:
            shapes.append(f"ERROR:{type(exc).__name__}:{exc}")
        t = infer_datetime_from_path(path)
        if t is not None and t not in sample_times:
            sample_times.append(t)

    if not sample_times and era5_dir.exists():
        sample_times = discover_era5_target_times(era5_dir, 2010, 2024, TARGET_VARS, debug_limit=1)

    target_stack_shape = None
    target_stack_error = None
    first_time = sample_times[0] if sample_times else None
    if first_time is not None:
        try:
            target_stack_shape = list(load_era5_target_array(era5_dir, first_time, TARGET_VARS, grid_shape=grid_shape).shape)
        except Exception as exc:
            target_stack_error = f"{type(exc).__name__}:{exc}"

    return {
        "era5_dir": str(era5_dir),
        "file_count": count,
        "sample_shapes": shapes,
        "per_variable_layout_supported": True,
        "expected_variable_filename_example": "22:00:00-t-1000.npy",
        "sample_target_time": first_time.isoformat() if first_time else None,
        "sample_tq13_stack_shape": target_stack_shape,
        "sample_tq13_stack_error": target_stack_error,
        "tq_vars_expected": TARGET_VARS,
        "tq_vars_in_default_era5_order": all(v in DEFAULT_ERA5_VARS for v in TARGET_VARS),
        "pressure_levels_complete": all(f"t-{p}" in TARGET_VARS and f"q-{p}" in TARGET_VARS for p in [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]),
    }


def matching_report(obs_dir: Path, era5_dir: Path, sensors: List[str], start: datetime, samples: int, dt_hours: int, window_start: int, window_end: int, dt_obs: int) -> Dict[str, Any]:
    target_times = [start + timedelta(hours=i * dt_hours) for i in range(samples)]
    roots = {canonical_sensor(s): find_sensor_root(obs_dir, canonical_sensor(s)) for s in sensors}
    ok_era5 = 0
    per_time_counts = []
    for t in target_times:
        era_ok = find_era5_file(era5_dir, t, TARGET_VARS) is not None
        ok_era5 += int(era_ok)
        counts = {"target_time": t.isoformat(), "era5": int(era_ok)}
        for s, root in roots.items():
            n = 0
            for off in range(window_start, window_end + 1, max(1, dt_obs)):
                tt = t + timedelta(hours=off)
                suffixes = ["brightness_temperature_value.npy", "obs_value.npy", "data.npy", "values.npy"]
                if find_obs_file(root, tt, suffixes) is not None:
                    n += 1
            counts[s] = n
        per_time_counts.append(counts)
    full_match = sum(1 for c in per_time_counts if c["era5"] and all(c[canonical_sensor(s)] > 0 for s in sensors))
    return {
        "sampled_target_times": len(target_times),
        "era5_match_rate": pct(ok_era5 / max(1, len(target_times))),
        "all_sensor_window_match_rate": pct(full_match / max(1, len(target_times))),
        "per_target_time_counts": per_time_counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--obs_dir", required=True)
    parser.add_argument("--era5_dir", required=True)
    parser.add_argument("--sensors", nargs="+", default=["atms", "amsua", "mhs", "hrs4", "gdas_prebufr"])
    parser.add_argument("--grid_shape", nargs=2, type=int, default=[181, 360])
    parser.add_argument("--max_samples", type=int, default=5)
    parser.add_argument("--match_start", default="2023-01-01T00:00:00")
    parser.add_argument("--match_samples", type=int, default=16)
    parser.add_argument("--dt_hours", type=int, default=6)
    parser.add_argument("--obs_window_start", type=int, default=-12)
    parser.add_argument("--obs_window_end", type=int, default=0)
    parser.add_argument("--dt_obs", type=int, default=3)
    args = parser.parse_args()

    obs_dir = Path(args.obs_dir)
    era5_dir = Path(args.era5_dir)
    report = {
        "observation_summaries": [summarize_sensor(obs_dir, s, tuple(args.grid_shape), args.max_samples) for s in args.sensors],
        "era5_summary": summarize_era5(era5_dir, tuple(args.grid_shape), args.max_samples),
        "time_matching": matching_report(
            obs_dir, era5_dir, args.sensors, datetime.fromisoformat(args.match_start), args.match_samples,
            args.dt_hours, args.obs_window_start, args.obs_window_end, args.dt_obs,
        ),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
