# -*- coding: utf-8 -*-
"""ESFM-style retrieval dataset for XiChen observation npy files.

This dataset is intentionally conservative: it never invents observation
field names.  It obtains field names from schema json / npz / dict-like npy
files when those are available, and otherwise only reports generic channel
indices.  It supports both XiChen gridded 1-degree files and point-like dict /
npz observation files that contain latitude/longitude arrays.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

LOG = logging.getLogger(__name__)

PRESSURE_LEVELS: List[int] = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
TARGET_VARS: List[str] = [f"t-{p}" for p in PRESSURE_LEVELS] + [f"q-{p}" for p in PRESSURE_LEVELS]
DEFAULT_ERA5_VARS: List[str] = [
    "t2m", "u10", "v10", "msl",
    *[f"z-{p}" for p in PRESSURE_LEVELS],
    *[f"u-{p}" for p in PRESSURE_LEVELS],
    *[f"v-{p}" for p in PRESSURE_LEVELS],
    *[f"t-{p}" for p in PRESSURE_LEVELS],
    *[f"q-{p}" for p in PRESSURE_LEVELS],
]

SENSOR_ALIAS: Dict[str, str] = {
    "atms": "atms",
    "amsu-a": "amsua",
    "amsua": "amsua",
    "mhs": "mhs",
    "hirs": "hrs4",
    "hirs4": "hrs4",
    "hrs4": "hrs4",
    "gdas_prebufr": "gdas_prebufr",
    "gdas_prepbufr": "gdas_prebufr",
    "prepbufr": "gdas_prebufr",
    "prebufr": "gdas_prebufr",
    "GDAS_prebufr_corrected_npy_1.0deg": "gdas_prebufr",
    "gdas_prebufr_corrected_npy_1.0deg": "gdas_prebufr",
}
SATELLITE_SENSORS = {"atms", "amsua", "mhs", "hrs4"}
CONVENTIONAL_SENSORS = {"gdas_prebufr"}
FORBIDDEN_SENSORS = {"satwnd", "ascat"}

SENSOR_DIR_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "atms": ("1batms_merged_npy_1.0deg", "ATMS", "atms", "1batms"),
    "amsua": ("1bamsua_merged_npy_1.0deg", "AMSU-A", "AMSUA", "amsua", "1bamsua"),
    "mhs": ("1bmhs_merged_npy_1.0deg", "MHS", "mhs", "1bmhs"),
    "hrs4": ("1bhrs4_merged_npy_1.0deg", "HIRS4", "HRS4", "hrs4", "hirs4", "1bhrs4"),
    "gdas_prebufr": (
        "GDAS_prebufr_corrected_npy_1.0deg",
        "GDAS_prepbufr_merged_npy_1.0deg",
        "GDAS_prebufr_merged_npy_1.0deg",
        "gdas_prebufr",
        "gdas_prepbufr",
        "prepbufr",
    ),
}

TIME_FILE_RE = re.compile(r"(?P<h>\d{2}):(?P<m>\d{2}):(?P<s>\d{2})")
DATE_RE = re.compile(r"(?P<y>\d{4})[-/]?(?P<mo>\d{2})[-/]?(?P<d>\d{2})")


def canonical_sensor(name: str) -> str:
    """Map any supported spelling to the retrieval canonical sensor name."""
    if name in SENSOR_ALIAS:
        return SENSOR_ALIAS[name]
    lower = str(name).lower()
    if lower in SENSOR_ALIAS:
        return SENSOR_ALIAS[lower]
    raise ValueError(f"Unknown sensor alias {name!r}. Allowed aliases: {sorted(SENSOR_ALIAS)}")


def normalize_sensor_list(sensors: Any) -> List[str]:
    """Flatten Hydra/OmegaConf sensor config and canonicalize aliases.

    Accepts either the compact form::

        sensors: [atms, amsua, mhs, hrs4, gdas_prebufr]

    or the documented grouped form::

        sensors:
          satellite: [atms, amsua, mhs, hrs4]
          conventional: [gdas_prebufr]

    The grouping keys such as ``satellite`` and ``conventional`` are not sensor
    names; only their values are canonicalized.
    """
    raw: List[str] = []

    def visit(node: Any) -> None:
        if node is None:
            return
        if isinstance(node, str):
            raw.append(node)
            return
        if isinstance(node, Mapping) or hasattr(node, "items"):
            for value in dict(node.items()).values():
                visit(value)
            return
        if isinstance(node, (list, tuple, set)) or (hasattr(node, "__iter__") and not isinstance(node, (bytes, bytearray))):
            for item in node:
                visit(item)
            return
        raw.append(str(node))

    visit(sensors)
    normalized: List[str] = []
    for item in raw:
        sensor = canonical_sensor(item)
        if sensor not in normalized:
            normalized.append(sensor)
    return normalized


def _as_plain_dict(obj: Any) -> Dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, Mapping):
        return {str(k): v for k, v in obj.items()}
    # OmegaConf DictConfig implements .items but may not be a Mapping depending on version.
    if hasattr(obj, "items"):
        return {str(k): v for k, v in obj.items()}
    return {}


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def load_schema_fields(root: Optional[Path], sensor: str) -> List[str]:
    """Return field names from actual schema files only; never fabricate names."""
    if root is None or not root.exists():
        return []
    fields: List[str] = []
    for schema_path in sorted(root.glob("*.json")):
        data = _read_json(schema_path)
        if not data:
            continue
        # XiChen schemas often store "fields_in_order" under auxiliary_value.
        def visit(node: Any) -> None:
            if isinstance(node, Mapping):
                value = node.get("fields_in_order")
                if isinstance(value, list):
                    for item in value:
                        if isinstance(item, str) and item not in fields:
                            fields.append(item)
                for sub in node.values():
                    visit(sub)
            elif isinstance(node, list):
                for sub in node:
                    visit(sub)
        visit(data)
    return fields


def safe_np_load(path: Path) -> Any:
    """Load npy/npz files while preserving dict-like object arrays when present."""
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path, allow_pickle=True) as data:
            return {str(k): data[k] for k in data.files}
    arr = np.load(path, allow_pickle=True)
    if isinstance(arr, np.ndarray) and arr.dtype == object and arr.shape == ():
        item = arr.item()
        if isinstance(item, Mapping):
            return dict(item)
    return arr


def find_sensor_root(obs_dir: str | Path, sensor: str) -> Optional[Path]:
    root = Path(obs_dir)
    for candidate in SENSOR_DIR_CANDIDATES.get(sensor, (sensor,)):
        p = root / candidate
        if p.exists():
            return p
    # Case-insensitive fallback for filesystems / copied datasets with slightly different spelling.
    if root.exists():
        lower_candidates = {c.lower() for c in SENSOR_DIR_CANDIDATES.get(sensor, (sensor,))}
        for child in root.iterdir():
            if child.is_dir() and child.name.lower() in lower_candidates:
                return child
    return None


def time_subdir(root: Path, t: datetime) -> Path:
    return root / f"{t.year:04d}" / f"{t.year:04d}-{t.month:02d}-{t.day:02d}"


def _era5_parent(era5_dir: str | Path, t: datetime) -> Path:
    return time_subdir(Path(era5_dir), t)


def _era5_time_prefix(t: datetime) -> str:
    return f"{t.hour:02d}:{t.minute:02d}:{t.second:02d}"


def era5_var_filename(t: datetime, var_name: str) -> str:
    """Return XiChen variable-wise ERA5 filename, e.g. 22:00:00-t-1000.npy."""
    return f"{_era5_time_prefix(t)}-{str(var_name)}.npy"


def find_era5_variable_file(era5_dir: str | Path, t: datetime, var_name: str) -> Optional[Path]:
    """Find one variable-wise ERA5 file for ``var_name`` at time ``t``.

    The production layout reported by the user is::

        ERA5_ROOT/YYYY/YYYY-MM-DD/HH:MM:SS-t-1000.npy

    This helper also keeps small fallback patterns for copied or renamed local
    test data, but it never guesses variables that are not present on disk.
    """
    parent = _era5_parent(era5_dir, t)
    if not parent.exists():
        return None
    prefix = _era5_time_prefix(t)
    compact = f"{t.hour:02d}{t.minute:02d}{t.second:02d}"
    var = str(var_name)
    var_us = var.replace("-", "_")
    candidates = (
        parent / f"{prefix}-{var}.npy",
        parent / f"{prefix}_{var}.npy",
        parent / f"{prefix}.{var}.npy",
        parent / f"{compact}-{var}.npy",
        parent / f"{compact}_{var}.npy",
        parent / f"{prefix}-{var_us}.npy",
        parent / f"{prefix}_{var_us}.npy",
        parent / f"{compact}-{var_us}.npy",
        parent / f"{compact}_{var_us}.npy",
    )
    for path in candidates:
        if path.exists():
            return path
    # Conservative wildcard fallback.  Keep the exact variable token at the end
    # of the stem so t-100 is not accidentally matched by t-1000.
    for pattern in (f"{prefix}*{var}.npy", f"{compact}*{var}.npy"):
        for path in sorted(parent.glob(pattern)):
            if path.stem.endswith(var):
                return path
    return None


def find_era5_target_files(
    era5_dir: str | Path,
    t: datetime,
    target_vars: Sequence[str] = TARGET_VARS,
) -> Optional[List[Path]]:
    """Return all variable-wise T/Q target files in target_vars order, or None.

    This is the path used for the real ERA5 tree: one ``.npy`` per
    variable/pressure level, e.g. ``22:00:00-t-1000.npy``.
    """
    files: List[Path] = []
    for var in target_vars:
        path = find_era5_variable_file(era5_dir, t, str(var))
        if path is None:
            return None
        files.append(path)
    return files


def find_era5_file(
    era5_dir: str | Path,
    t: datetime,
    target_vars: Optional[Sequence[str]] = None,
) -> Optional[Path]:
    """Find an ERA5 target source for ``t``.

    Supports both layouts:

    1. combined tensor file: ``YYYY/YYYY-MM-DD/HH:MM:SS.npy``;
    2. variable-wise files: ``YYYY/YYYY-MM-DD/HH:MM:SS-t-1000.npy``.

    For variable-wise data the first target-variable path is returned only as an
    existence marker; actual loading is handled by :func:`load_era5_target_array`.
    """
    parent = _era5_parent(era5_dir, t)
    prefix = _era5_time_prefix(t)
    compact = f"{t.hour:02d}{t.minute:02d}{t.second:02d}"
    for name in (f"{prefix}.npy", f"{prefix}.npz", f"{compact}.npy", f"{compact}.npz"):
        path = parent / name
        if path.exists():
            return path

    variable_files = find_era5_target_files(era5_dir, t, list(target_vars or TARGET_VARS))
    if variable_files is not None:
        return variable_files[0]
    return None


def load_era5_target_array(
    era5_dir: str | Path,
    t: datetime,
    target_vars: Sequence[str],
    grid_shape: Sequence[int] = (181, 360),
    era5_vars: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Load ERA5 T/Q targets as ``[len(target_vars), H, W]``.

    Supports both XiChen layouts: a bundled ``HH:MM:SS.npy`` file or one file
    per variable, for example ``HH:MM:SS-t-1000.npy``.
    """
    root = Path(era5_dir)
    parent = _era5_parent(root, t)
    prefix = _era5_time_prefix(t)
    grid = (int(grid_shape[0]), int(grid_shape[1]))
    target_vars = list(map(str, target_vars))

    for name in (f"{prefix}.npy", f"{prefix}.npz", f"{t.hour:02d}{t.minute:02d}{t.second:02d}.npy"):
        combined = parent / name
        if not combined.exists():
            continue
        data = safe_np_load(combined)
        if isinstance(data, Mapping):
            missing = [v for v in target_vars if v not in data]
            if missing:
                raise KeyError(f"ERA5 dict/npz file {combined} is missing target variables: {missing}")
            return np.concatenate([coerce_chw(np.asarray(data[v]), grid)[:1] for v in target_vars], axis=0).astype(np.float32, copy=False)
        chw = coerce_chw(np.asarray(data), grid)
        if chw.shape[0] == len(target_vars):
            return chw.astype(np.float32, copy=False)
        vars_order = list(era5_vars or DEFAULT_ERA5_VARS)
        if all(v in vars_order for v in target_vars):
            indices = [vars_order.index(v) for v in target_vars]
            if chw.shape[0] >= max(indices) + 1:
                return chw[indices].astype(np.float32, copy=False)
        raise ValueError(
            f"ERA5 combined file {combined} has {chw.shape[0]} channels; cannot select {len(target_vars)} T/Q targets. "
            f"Pass era5_vars matching the file layout or use per-variable files like HH:MM:SS-t-1000.npy."
        )

    variable_files = find_era5_target_files(root, t, target_vars)
    if variable_files is not None:
        arrays: List[np.ndarray] = []
        for var, path in zip(target_vars, variable_files):
            arr = coerce_chw(safe_np_load(path), grid)
            if arr.shape[0] != 1:
                LOG.warning("ERA5 variable file %s for %s has %d channels; using channel 0.", path, var, arr.shape[0])
            arrays.append(arr[:1])
        return np.concatenate(arrays, axis=0).astype(np.float32, copy=False)

    missing = [v for v in target_vars if find_era5_variable_file(root, t, v) is None]
    example_files = ", ".join(era5_var_filename(t, v) for v in target_vars[:4])
    raise FileNotFoundError(
        f"ERA5 target files not found or incomplete for {t.isoformat()} under {root}. "
        f"Expected either combined file {parent / (prefix + '.npy')} or variable-wise files like {example_files} ... "
        f"Missing first variables: {missing[:8]}" + (" ..." if len(missing) > 8 else "")
    )


def discover_era5_target_times(
    era5_dir: str | Path,
    start_year: int,
    end_year: int,
    target_vars: Sequence[str] = TARGET_VARS,
    debug_limit: Optional[int] = None,
) -> List[datetime]:
    """Discover available target times from variable-wise ERA5 files.

    This is a fallback when configured ``dt_data`` timestamps do not hit actual
    files, for example if the directory is hourly and the first available sample
    is ``22:00:00-t-1000.npy``.
    """
    root = Path(era5_dir)
    times: List[datetime] = []
    seen = set()
    representatives = [target_vars[-1], target_vars[0]] if target_vars else [TARGET_VARS[-1]]
    for year in range(int(start_year), int(end_year)):
        year_dir = root / f"{year:04d}"
        if not year_dir.exists():
            continue
        for representative in representatives:
            for path in sorted(year_dir.rglob(f"*-{representative}.npy")):
                t = infer_datetime_from_path(path)
                if t is None or t.year < int(start_year) or t.year >= int(end_year):
                    continue
                key = t.isoformat()
                if key in seen:
                    continue
                if find_era5_target_files(root, t, target_vars) is None:
                    continue
                seen.add(key)
                times.append(t)
                if debug_limit is not None and len(times) >= int(debug_limit):
                    return sorted(times)
            if times:
                break
    return sorted(times)


def era5_targets_available(
    era5_dir: str | Path,
    t: datetime,
    target_vars: Sequence[str] = TARGET_VARS,
) -> bool:
    """True when either stacked ERA5 or all per-variable T/Q files exist."""
    return find_era5_file(era5_dir, t, target_vars) is not None


def scan_era5_target_times(
    era5_dir: str | Path,
    start: datetime,
    end: datetime,
    target_vars: Sequence[str] = TARGET_VARS,
    dt_hours: int = 6,
    limit: Optional[int] = None,
) -> List[datetime]:
    """Compatibility wrapper used by tools: discover and optionally stride times."""
    times = discover_era5_target_times(
        era5_dir, start.year, end.year + 1, target_vars=target_vars, debug_limit=None
    )
    times = [t for t in times if start <= t < end]
    if dt_hours > 1 and len(times) > 1:
        times = times[::max(1, int(dt_hours))]
    if limit is not None:
        times = times[: int(limit)]
    return times


def _candidate_obs_paths(root: Path, t: datetime, suffixes: Sequence[str]) -> Iterable[Path]:
    parent = time_subdir(root, t)
    time_prefix = f"{t.hour:02d}:{t.minute:02d}:{t.second:02d}"
    for suffix in suffixes:
        yield parent / f"{time_prefix}-{suffix}"
    if parent.exists():
        for suffix in suffixes:
            yield from sorted(parent.glob(f"{time_prefix}*{suffix}"))


def find_obs_file(root: Optional[Path], t: datetime, suffixes: Sequence[str]) -> Optional[Path]:
    if root is None:
        return None
    for path in _candidate_obs_paths(root, t, suffixes):
        if path.exists():
            return path
    return None


def infer_datetime_from_path(path: Path) -> Optional[datetime]:
    """Infer datetime from XiChen-style path segments and filename."""
    file_match = TIME_FILE_RE.search(path.name)
    date_match: Optional[re.Match[str]] = None
    for part in reversed(path.parts):
        date_match = DATE_RE.search(part)
        if date_match:
            break
    if not (file_match and date_match):
        return None
    try:
        return datetime(
            int(date_match.group("y")), int(date_match.group("mo")), int(date_match.group("d")),
            int(file_match.group("h")), int(file_match.group("m")), int(file_match.group("s")),
        )
    except ValueError:
        return None


def coerce_chw(array: np.ndarray, grid_shape: Tuple[int, int]) -> np.ndarray:
    """Convert common gridded npy layouts to [C, H, W]."""
    arr = np.asarray(array)
    arr = np.squeeze(arr)
    h, w = int(grid_shape[0]), int(grid_shape[1])
    if arr.ndim == 0:
        return np.full((1, h, w), float(arr), dtype=np.float32)
    if arr.ndim == 1:
        raise ValueError(f"1-D array cannot be coerced to gridded [C,H,W] without lat/lon fields: {arr.shape}")
    if arr.ndim == 2:
        if arr.shape != (h, w):
            raise ValueError(f"2-D array shape {arr.shape} does not match grid {(h, w)}")
        return arr.reshape(1, h, w).astype(np.float32, copy=False)
    if arr.ndim == 3:
        if arr.shape[-2:] == (h, w):
            return arr.astype(np.float32, copy=False)
        if arr.shape[:2] == (h, w):
            return np.moveaxis(arr, -1, 0).astype(np.float32, copy=False)
        if arr.shape[1:] == (h, w):
            return arr.astype(np.float32, copy=False)
    if arr.ndim == 4:
        # Common [T,C,H,W] or [C,H,W,1] cases: merge leading non-spatial axes into C.
        if arr.shape[-2:] == (h, w):
            return arr.reshape((-1, h, w)).astype(np.float32, copy=False)
        if arr.shape[-3:-1] == (h, w):
            arr = np.moveaxis(arr, -1, 0)
            return arr.reshape((-1, h, w)).astype(np.float32, copy=False)
    raise ValueError(f"Cannot coerce array shape {arr.shape} to [C,{h},{w}]")


def _first_existing_key(data: Mapping[str, Any], candidates: Sequence[str]) -> Optional[str]:
    lower = {str(k).lower(): str(k) for k in data.keys()}
    for cand in candidates:
        if cand in data:
            return cand
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def scatter_points_to_grid(
    values: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    grid_shape: Tuple[int, int],
    channel_ids: Optional[np.ndarray] = None,
    default_channels: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Scatter point observations onto a regular 1-degree [181, 360] grid by averaging."""
    h, w = int(grid_shape[0]), int(grid_shape[1])
    lat = np.asarray(lat).reshape(-1)
    lon = np.asarray(lon).reshape(-1)
    values = np.asarray(values)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    if values.ndim > 2:
        values = values.reshape(values.shape[0], -1)
    n = min(values.shape[0], lat.shape[0], lon.shape[0])
    values, lat, lon = values[:n], lat[:n], lon[:n]
    valid_geo = np.isfinite(lat) & np.isfinite(lon) & (lat >= -90) & (lat <= 90)
    lon_wrapped = ((lon + 180.0) % 360.0) - 180.0
    valid_geo &= np.isfinite(lon_wrapped)
    row = np.rint(90.0 - lat).astype(np.int64)
    col = np.rint((lon_wrapped + 180.0) % 360.0).astype(np.int64)
    valid_geo &= (row >= 0) & (row < h) & (col >= 0) & (col < w)

    if channel_ids is not None:
        ch = np.asarray(channel_ids).reshape(-1)[:n]
        valid_ch = np.isfinite(ch) & (ch >= 0)
        valid = valid_geo & valid_ch
        ch_int = ch.astype(np.int64)
        c = int(max(default_channels or 0, int(ch_int[valid].max()) + 1 if valid.any() else 1))
        out = np.zeros((c, h, w), dtype=np.float32)
        counts = np.zeros((c, h, w), dtype=np.float32)
        scalar_values = values[:, 0]
        for idx in np.where(valid & np.isfinite(scalar_values))[0]:
            out[ch_int[idx], row[idx], col[idx]] += float(scalar_values[idx])
            counts[ch_int[idx], row[idx], col[idx]] += 1.0
    else:
        c = int(default_channels or values.shape[1])
        if values.shape[1] < c:
            pad = np.full((values.shape[0], c - values.shape[1]), np.nan, dtype=values.dtype)
            values = np.concatenate([values, pad], axis=1)
        out = np.zeros((c, h, w), dtype=np.float32)
        counts = np.zeros((c, h, w), dtype=np.float32)
        for ci in range(c):
            scalar_values = values[:, ci]
            valid = valid_geo & np.isfinite(scalar_values)
            for idx in np.where(valid)[0]:
                out[ci, row[idx], col[idx]] += float(scalar_values[idx])
                counts[ci, row[idx], col[idx]] += 1.0
    mask = counts > 0
    out[mask] = out[mask] / counts[mask]
    out[~mask] = 0.0
    return out.astype(np.float32), mask.astype(np.float32)


def dict_to_chw(data: Mapping[str, Any], grid_shape: Tuple[int, int], default_channels: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Convert actual dict/npz contents to [C,H,W], returning fields from the file."""
    fields = list(map(str, data.keys()))
    lat_key = _first_existing_key(data, ("lat", "latitude", "obs_latitude", "lats"))
    lon_key = _first_existing_key(data, ("lon", "longitude", "obs_longitude", "lons"))
    value_key = _first_existing_key(data, (
        "values", "value", "obs_value", "brightness_temperature_value", "data", "measurement", "measurements"
    ))
    channel_key = _first_existing_key(data, ("channel", "channel_id", "variable_id", "var_id", "type_id"))
    if lat_key and lon_key and value_key:
        return (*scatter_points_to_grid(
            values=np.asarray(data[value_key]),
            lat=np.asarray(data[lat_key]),
            lon=np.asarray(data[lon_key]),
            grid_shape=grid_shape,
            channel_ids=np.asarray(data[channel_key]) if channel_key else None,
            default_channels=default_channels,
        ), fields)

    # Prefer explicitly named gridded arrays.
    for key in (value_key, "brightness_temperature_value", "obs_value", "data"):
        if key and key in data:
            try:
                arr = coerce_chw(np.asarray(data[key]), grid_shape)
                mask = np.isfinite(arr).astype(np.float32)
                return arr.astype(np.float32), mask, fields
            except Exception:
                pass

    # Last resort: stack every numeric grid-like array that matches the grid.  The field names
    # are still the actual dict keys.
    grids: List[np.ndarray] = []
    grid_fields: List[str] = []
    for key, value in data.items():
        try:
            arr = coerce_chw(np.asarray(value), grid_shape)
        except Exception:
            continue
        grids.append(arr)
        grid_fields.extend([str(key)] if arr.shape[0] == 1 else [f"{key}:{i}" for i in range(arr.shape[0])])
    if not grids:
        raise ValueError(f"No gridded or point-like observation values found in keys: {fields}")
    out = np.concatenate(grids, axis=0).astype(np.float32)
    return out, np.isfinite(out).astype(np.float32), grid_fields


def data_to_chw(data: Any, grid_shape: Tuple[int, int], default_channels: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Convert npy/npz/dict data to [C,H,W] plus mask and actual fields."""
    if isinstance(data, Mapping):
        return dict_to_chw(data, grid_shape, default_channels=default_channels)
    arr = coerce_chw(np.asarray(data), grid_shape)
    return arr.astype(np.float32), np.isfinite(arr).astype(np.float32), []


def pad_or_truncate_channels(arr: np.ndarray, channels: int) -> np.ndarray:
    if arr.shape[0] == channels:
        return arr
    if arr.shape[0] > channels:
        return arr[:channels]
    pad = np.zeros((channels - arr.shape[0], arr.shape[1], arr.shape[2]), dtype=arr.dtype)
    return np.concatenate([arr, pad], axis=0)


def load_target_stats(scale_dir: str | Path, target_vars: Sequence[str], require: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Load target mean/std.  Clear error includes generation instructions."""
    root = Path(scale_dir)
    retrieval_mean = root / "retrieval_tq13_mean.npy"
    retrieval_std = root / "retrieval_tq13_std.npy"
    if retrieval_mean.exists() and retrieval_std.exists():
        mean = np.load(retrieval_mean).astype(np.float32)
        std = np.load(retrieval_std).astype(np.float32)
        return mean.reshape(-1), np.maximum(std.reshape(-1), 1e-8)

    mean_npz = root / "normalize_mean.npz"
    std_npz = root / "normalize_std.npz"
    if mean_npz.exists() and std_npz.exists():
        mean_dict = dict(np.load(mean_npz, allow_pickle=True))
        std_dict = dict(np.load(std_npz, allow_pickle=True))
        missing = [v for v in target_vars if v not in mean_dict or v not in std_dict]
        if not missing:
            mean = np.concatenate([np.asarray(mean_dict[v]).reshape(1) for v in target_vars]).astype(np.float32)
            std = np.concatenate([np.asarray(std_dict[v]).reshape(1) for v in target_vars]).astype(np.float32)
            return mean, np.maximum(std, 1e-8)

    message = (
        f"Target normalization statistics were not found under {root}. Expected either\n"
        f"  - retrieval_tq13_mean.npy and retrieval_tq13_std.npy, or\n"
        f"  - normalize_mean.npz and normalize_std.npz with all target keys.\n"
        f"Generate them with:\n"
        f"  python tools/generate_tq13_mean_std.py --era5_dir /public02/data/era5_np181x360_level13 "
        f"--scale_dir {root}\n"
    )
    if require:
        raise FileNotFoundError(message)
    LOG.warning(message + "Falling back to mean=0/std=1 because require_scale=False.")
    return np.zeros(len(target_vars), dtype=np.float32), np.ones(len(target_vars), dtype=np.float32)


@dataclass
class SensorSpec:
    name: str
    root: Optional[Path]
    channels: int
    fields: List[str]
    mode: str


class RetrievalNpyDataset(Dataset):
    """Multi-source observation to ERA5 T/Q profile retrieval dataset.

    Returns a dictionary whose main tensors have the following shapes:
    - observations[sensor]: [T, C_sensor, 181, 360]
    - masks[sensor]:        [T, C_sensor, 181, 360]
    - target:               [26, 181, 360]
    - target_mask:          [26, 181, 360]
    """

    def __init__(
        self,
        obs_dir: str,
        era5_dir: str,
        scale_dir: str,
        sensors: Sequence[str],
        mode: str,
        start_year: int,
        end_year: int,
        target_vars: Optional[Sequence[str]] = None,
        pressure_levels: Optional[Sequence[int]] = None,
        era5_vars: Optional[Sequence[str]] = None,
        grid_shape: Sequence[int] = (181, 360),
        obs_window: Optional[Mapping[str, Any]] = None,
        dt_obs: int = 3,
        dt_data: int = 6,
        debug: bool = False,
        debug_num_samples: int = 8,
        lookahead: bool = False,
        include_auxiliary: bool = True,
        q_log_transform: bool = False,
        strict_time_matching: bool = True,
        require_scale: bool = True,
        sensor_channels: Optional[Mapping[str, int]] = None,
        qc: Optional[Mapping[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.obs_dir = Path(obs_dir)
        self.era5_dir = Path(era5_dir)
        self.scale_dir = Path(scale_dir)
        self.mode = str(mode)
        self.grid_shape = (int(grid_shape[0]), int(grid_shape[1]))
        self.pressure_levels = list(map(int, pressure_levels or PRESSURE_LEVELS))
        self.target_vars = list(target_vars or ([f"t-{p}" for p in self.pressure_levels] + [f"q-{p}" for p in self.pressure_levels]))
        self.era5_vars = list(era5_vars or DEFAULT_ERA5_VARS)
        self.dt_obs = int(dt_obs)
        self.dt_data = int(dt_data)
        self.debug = bool(debug)
        self.debug_num_samples = int(debug_num_samples)
        self.lookahead = bool(lookahead)
        self.include_auxiliary = bool(include_auxiliary)
        self.q_log_transform = bool(q_log_transform)
        self.strict_time_matching = bool(strict_time_matching)
        self.qc = _as_plain_dict(qc)
        self.sensor_channel_overrides = {canonical_sensor(k): int(v) for k, v in _as_plain_dict(sensor_channels).items()} if sensor_channels else {}

        self.sensors = normalize_sensor_list(sensors)
        forbidden = [s for s in self.sensors if s in FORBIDDEN_SENSORS]
        if forbidden:
            raise ValueError(f"Retrieval task must not read {forbidden}; use only ATMS/AMSUA/MHS/HRS4/GDAS PREPBUFR.")
        if "gdas_prebufr" not in self.sensors:
            raise ValueError("gdas_prebufr is required for this retrieval task and cannot be omitted.")

        win = _as_plain_dict(obs_window)
        self.obs_window_start = int(win.get("start_hours", -12))
        self.obs_window_end = int(win.get("end_hours", 0))
        if not self.lookahead and self.obs_window_end > 0:
            raise ValueError("lookahead is disabled, but obs_window.end_hours > 0 would use future observations.")
        if self.obs_window_start > self.obs_window_end:
            raise ValueError("obs_window.start_hours must be <= obs_window.end_hours")
        self.obs_offsets = list(range(self.obs_window_start, self.obs_window_end + 1, max(1, self.dt_obs)))
        if not self.obs_offsets:
            self.obs_offsets = [0]

        self.target_mean, self.target_std = load_target_stats(self.scale_dir, self.target_vars, require=require_scale)
        self.target_indices = self._build_target_indices()
        self.sensor_specs = {sensor: self._inspect_sensor(sensor) for sensor in self.sensors}
        self.target_times = self._build_target_times(int(start_year), int(end_year))
        if not self.target_times:
            raise RuntimeError(
                f"No ERA5 target files found for mode={self.mode}, years=[{start_year},{end_year}), "
                f"era5_dir={self.era5_dir}, dt_data={self.dt_data}."
            )

    def _build_target_indices(self) -> List[int]:
        if all(v in self.era5_vars for v in self.target_vars):
            return [self.era5_vars.index(v) for v in self.target_vars]
        return list(range(len(self.target_vars)))

    def _build_target_times(self, start_year: int, end_year: int) -> List[datetime]:
        start = datetime(start_year, 1, 1, 0, 0, 0)
        end = datetime(start_year, 1, 8, 0, 0, 0) if self.debug else datetime(end_year, 1, 1, 0, 0, 0)
        out: List[datetime] = []
        t = start
        while t < end:
            if (not self.strict_time_matching) or find_era5_file(self.era5_dir, t, self.target_vars) is not None:
                out.append(t)
                if self.debug and len(out) >= self.debug_num_samples:
                    break
            t += timedelta(hours=self.dt_data)

        if out:
            return out

        # Fallback for the actual /public02 ERA5 tree when timestamps are not
        # exactly the configured 00/06/12/18 sequence.
        discovered = discover_era5_target_times(
            self.era5_dir,
            start_year,
            end_year,
            self.target_vars,
            debug_limit=self.debug_num_samples if self.debug else None,
        )
        if discovered:
            LOG.warning(
                "No ERA5 files matched configured dt_data=%sh schedule in [%s,%s); "
                "using %d discovered variable-wise ERA5 target times instead. First=%s",
                self.dt_data, start_year, end_year, len(discovered), discovered[0].isoformat(),
            )
        return discovered

    def _inspect_sensor(self, sensor: str) -> SensorSpec:
        root = find_sensor_root(self.obs_dir, sensor)
        fields = load_schema_fields(root, sensor)
        mode = "station" if sensor == "gdas_prebufr" else "satellite"
        if sensor in self.sensor_channel_overrides:
            return SensorSpec(sensor, root, self.sensor_channel_overrides[sensor], fields, mode)
        channels = 0
        if root and root.exists():
            suffixes = ["brightness_temperature_value.npy", "obs_value.npy", "data.npy", "values.npy"]
            for suffix in suffixes:
                for path in sorted(root.rglob(f"*{suffix}"))[:32]:
                    try:
                        arr, _, actual_fields = data_to_chw(safe_np_load(path), self.grid_shape)
                        channels = int(arr.shape[0])
                        if actual_fields and not fields:
                            fields = actual_fields
                        break
                    except Exception:
                        continue
                if channels:
                    break
            if self.include_auxiliary and sensor in SATELLITE_SENSORS:
                # If auxiliary is concatenated at runtime, account for it when possible.
                aux_channels = 0
                for path in sorted(root.rglob("*auxiliary_value.npy"))[:16]:
                    try:
                        aux, _, aux_fields = data_to_chw(safe_np_load(path), self.grid_shape)
                        aux_channels = int(aux.shape[0])
                        if aux_fields:
                            fields = aux_fields + fields
                        break
                    except Exception:
                        continue
                channels += aux_channels
        if channels <= 0:
            channels = 1
            LOG.warning("Could not infer channel count for sensor=%s under %s; using fallback C=1.", sensor, root)
        return SensorSpec(sensor, root, channels, fields, mode)

    def __len__(self) -> int:
        return len(self.target_times)

    def _load_era5_target(self, t: datetime) -> Tuple[torch.Tensor, torch.Tensor]:
        arr = load_era5_target_array(
            self.era5_dir,
            t,
            target_vars=self.target_vars,
            grid_shape=self.grid_shape,
            era5_vars=self.era5_vars,
        ).astype(np.float32, copy=False)
        mask = np.isfinite(arr).astype(np.float32)
        if self.q_log_transform:
            q_slice = slice(len(self.pressure_levels), 2 * len(self.pressure_levels))
            arr[q_slice] = np.log1p(np.clip(arr[q_slice], a_min=0.0, a_max=None))
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        arr = (arr - self.target_mean[:, None, None]) / self.target_std[:, None, None]
        arr = arr * mask
        return torch.from_numpy(arr.astype(np.float32)), torch.from_numpy(mask.astype(np.float32))

    def _load_mask(self, sensor: str, t: datetime, channels: int, main_mask: np.ndarray) -> np.ndarray:
        root = self.sensor_specs[sensor].root
        mask_path = find_obs_file(root, t, ["mask.npy", "obs_mask.npy", "valid_mask.npy"])
        if mask_path is None:
            return np.broadcast_to(main_mask[:1], (channels, *self.grid_shape)).astype(np.float32) if main_mask.shape[0] == 1 else pad_or_truncate_channels(main_mask, channels)
        try:
            mask_data = safe_np_load(mask_path)
            mask, _, _ = data_to_chw(mask_data, self.grid_shape, default_channels=channels)
            mask = (mask > 0).astype(np.float32)
            if mask.shape[0] == 1 and channels > 1:
                mask = np.broadcast_to(mask, (channels, *self.grid_shape)).copy()
            return pad_or_truncate_channels(mask, channels)
        except Exception as exc:
            LOG.warning("Failed to load mask %s for %s at %s: %s; using finite mask.", mask_path, sensor, t, exc)
            return pad_or_truncate_channels(main_mask, channels)

    def _apply_qc(self, sensor: str, values: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        finite = np.isfinite(values)
        mask = mask.astype(bool) & finite
        if sensor in SATELLITE_SENSORS:
            lo, hi = self.qc.get("microwave_bt_range", [0, 400])
            # Only apply BT range to channels that look like BT values.  Auxiliary fields may be
            # outside this range and are protected by include_auxiliary handling below.
            plausible = (values >= float(lo)) & (values <= float(hi))
            mask = mask & plausible
        values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        values = values * mask.astype(np.float32)
        return values, mask.astype(np.float32)

    def _load_sensor_at_time(self, sensor: str, t: datetime) -> Tuple[np.ndarray, np.ndarray]:
        spec = self.sensor_specs[sensor]
        if spec.root is None:
            return np.zeros((spec.channels, *self.grid_shape), dtype=np.float32), np.zeros((spec.channels, *self.grid_shape), dtype=np.float32)

        if sensor in SATELLITE_SENSORS:
            data_path = find_obs_file(spec.root, t, ["brightness_temperature_value.npy", "obs_value.npy", "data.npy", "values.npy"])
        else:
            data_path = find_obs_file(spec.root, t, ["obs_value.npy", "data.npy", "values.npy", "brightness_temperature_value.npy"])
        if data_path is None:
            return np.zeros((spec.channels, *self.grid_shape), dtype=np.float32), np.zeros((spec.channels, *self.grid_shape), dtype=np.float32)

        values, finite_mask, _ = data_to_chw(safe_np_load(data_path), self.grid_shape, default_channels=spec.channels)
        main_channels = values.shape[0]
        values, finite_mask = self._apply_qc(sensor, values, finite_mask)

        if self.include_auxiliary and sensor in SATELLITE_SENSORS:
            aux_path = find_obs_file(spec.root, t, ["auxiliary_value.npy", "metadata.npy"])
            if aux_path is not None:
                try:
                    aux, aux_mask, _ = data_to_chw(safe_np_load(aux_path), self.grid_shape)
                    aux = np.nan_to_num(aux.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                    aux_mask = np.isfinite(aux).astype(np.float32)
                    values = np.concatenate([aux, values], axis=0)
                    finite_mask = np.concatenate([aux_mask, finite_mask], axis=0)
                except Exception as exc:
                    LOG.warning("Failed to load auxiliary file %s for %s at %s: %s", aux_path, sensor, t, exc)

        values = pad_or_truncate_channels(values, spec.channels)
        finite_mask = pad_or_truncate_channels(finite_mask, spec.channels)
        mask = self._load_mask(sensor, t, spec.channels, finite_mask)
        # If a 2-D mask was broadcast to all channels, keep it.  If no mask existed, finite_mask is used.
        values = values * mask
        return values.astype(np.float32), mask.astype(np.float32)

    def _load_sensor_window(self, sensor: str, target_time: datetime) -> Tuple[torch.Tensor, torch.Tensor]:
        values: List[np.ndarray] = []
        masks: List[np.ndarray] = []
        for off in self.obs_offsets:
            obs_time = target_time + timedelta(hours=int(off))
            val, mask = self._load_sensor_at_time(sensor, obs_time)
            values.append(val)
            masks.append(mask)
        return torch.from_numpy(np.stack(values, axis=0)), torch.from_numpy(np.stack(masks, axis=0))

    def __getitem__(self, index: int) -> Dict[str, Any]:
        if index < 0:
            index += len(self)
        target_time = self.target_times[int(index)]
        target, target_mask = self._load_era5_target(target_time)
        observations: Dict[str, torch.Tensor] = {}
        masks: Dict[str, torch.Tensor] = {}
        obs_counts: Dict[str, torch.Tensor] = {}
        for sensor in self.sensors:
            obs, mask = self._load_sensor_window(sensor, target_time)
            observations[sensor] = obs
            masks[sensor] = mask
            obs_counts[sensor] = mask.sum().to(torch.float32)
        return {
            "observations": observations,
            "masks": masks,
            "target": target,
            "target_mask": target_mask,
            "target_time": target_time.isoformat(),
            "obs_counts": obs_counts,
            "sensor_fields": {s: self.sensor_specs[s].fields for s in self.sensors},
            "sensor_channels": {s: self.sensor_specs[s].channels for s in self.sensors},
            "target_vars": self.target_vars,
            "pressure_levels": self.pressure_levels,
        }


def retrieval_collate_fn(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    sensors = list(batch[0]["observations"].keys())
    observations = {s: torch.stack([item["observations"][s] for item in batch], dim=0) for s in sensors}
    masks = {s: torch.stack([item["masks"][s] for item in batch], dim=0) for s in sensors}
    obs_counts = {s: torch.stack([item["obs_counts"][s] for item in batch], dim=0) for s in sensors}
    return {
        "observations": observations,
        "masks": masks,
        "target": torch.stack([item["target"] for item in batch], dim=0),
        "target_mask": torch.stack([item["target_mask"] for item in batch], dim=0),
        "target_time": [item["target_time"] for item in batch],
        "obs_counts": obs_counts,
        "sensor_fields": batch[0]["sensor_fields"],
        "sensor_channels": batch[0]["sensor_channels"],
        "target_vars": batch[0]["target_vars"],
        "pressure_levels": batch[0]["pressure_levels"],
    }
