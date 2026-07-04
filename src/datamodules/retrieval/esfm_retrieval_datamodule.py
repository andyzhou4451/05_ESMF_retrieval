# -*- coding: utf-8 -*-
"""DataModule for the ESFM-style XiChen T/Q retrieval task."""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, DistributedSampler

from .esfm_retrieval_dataset import RetrievalNpyDataset, retrieval_collate_fn, normalize_sensor_list


class ESFMRetrievalDataModule:
    """Pure PyTorch DataModule used by ``src.pipeline.retrieval.trainer``.

    It creates train/val/test datasets without touching the existing forecast,
    obsoperator or assimilate datamodules.
    """

    def __init__(
        self,
        obs_dir: str,
        era5_dir: str,
        scale_dir: str,
        sensors: Sequence[str],
        start_train_year: int,
        start_val_year: int,
        start_test_year: int,
        end_year: int,
        target_vars: Optional[Sequence[str]] = None,
        pressure_levels: Optional[Sequence[int]] = None,
        era5_vars: Optional[Sequence[str]] = None,
        grid_shape: Sequence[int] = (181, 360),
        obs_window: Optional[Mapping[str, Any]] = None,
        dt_obs: int = 3,
        dt_data: int = 6,
        batch_size: int = 2,
        num_workers: int = 4,
        shuffle: bool = True,
        pin_memory: bool = True,
        prefetch_factor: int = 2,
        persistent_workers: bool = True,
        seed: int = 1024,
        debug: bool = False,
        debug_num_samples: int = 8,
        lookahead: bool = False,
        include_auxiliary: bool = True,
        q_log_transform: bool = False,
        strict_time_matching: bool = True,
        require_scale: bool = True,
        sensor_channels: Optional[Mapping[str, int]] = None,
        qc: Optional[Mapping[str, Any]] = None,
        distributed: bool = False,
        num_replicas: int = 1,
        rank: int = 0,
    ) -> None:
        self.obs_dir = obs_dir
        self.era5_dir = era5_dir
        self.scale_dir = scale_dir
        self.sensors = normalize_sensor_list(sensors)
        self.start_train_year = int(start_train_year)
        self.start_val_year = int(start_val_year)
        self.start_test_year = int(start_test_year)
        self.end_year = int(end_year)
        self.target_vars = list(target_vars) if target_vars is not None else None
        self.pressure_levels = list(pressure_levels) if pressure_levels is not None else None
        self.era5_vars = list(era5_vars) if era5_vars is not None else None
        self.grid_shape = list(grid_shape)
        self.obs_window = obs_window
        self.dt_obs = int(dt_obs)
        self.dt_data = int(dt_data)
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)
        self.shuffle = bool(shuffle)
        self.pin_memory = bool(pin_memory)
        self.prefetch_factor = int(prefetch_factor)
        self.persistent_workers = bool(persistent_workers)
        self.seed = int(seed)
        self.debug = bool(debug)
        self.debug_num_samples = int(debug_num_samples)
        self.lookahead = bool(lookahead)
        self.include_auxiliary = bool(include_auxiliary)
        self.q_log_transform = bool(q_log_transform)
        self.strict_time_matching = bool(strict_time_matching)
        self.require_scale = bool(require_scale)
        self.sensor_channels = sensor_channels
        self.qc = qc
        self.distributed = bool(distributed)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)

        self.train_data: Optional[RetrievalNpyDataset] = None
        self.val_data: Optional[RetrievalNpyDataset] = None
        self.test_data: Optional[RetrievalNpyDataset] = None

    def _make_dataset(self, mode: str, start_year: int, end_year: int) -> RetrievalNpyDataset:
        return RetrievalNpyDataset(
            obs_dir=self.obs_dir,
            era5_dir=self.era5_dir,
            scale_dir=self.scale_dir,
            sensors=self.sensors,
            mode=mode,
            start_year=start_year,
            end_year=end_year,
            target_vars=self.target_vars,
            pressure_levels=self.pressure_levels,
            era5_vars=self.era5_vars,
            grid_shape=self.grid_shape,
            obs_window=self.obs_window,
            dt_obs=self.dt_obs,
            dt_data=self.dt_data,
            debug=self.debug,
            debug_num_samples=self.debug_num_samples,
            lookahead=self.lookahead,
            include_auxiliary=self.include_auxiliary,
            q_log_transform=self.q_log_transform,
            strict_time_matching=self.strict_time_matching,
            require_scale=self.require_scale,
            sensor_channels=self.sensor_channels,
            qc=self.qc,
        )

    def setup(self) -> None:
        if self.train_data is None:
            self.train_data = self._make_dataset("train", self.start_train_year, self.start_val_year)
        if self.val_data is None:
            self.val_data = self._make_dataset("val", self.start_val_year, self.start_test_year)
        if self.test_data is None:
            self.test_data = self._make_dataset("test", self.start_test_year, self.end_year)

    def _worker_init_fn(self, worker_id: int) -> None:
        worker_seed = self.seed + self.rank * 10000 + worker_id
        np.random.seed(worker_seed)

    def _sampler(self, dataset, shuffle: bool):
        if self.distributed and self.num_replicas > 1:
            return DistributedSampler(dataset, num_replicas=self.num_replicas, rank=self.rank, shuffle=shuffle)
        return None

    def _loader(self, dataset, shuffle: bool, drop_last: bool) -> DataLoader:
        sampler = self._sampler(dataset, shuffle=shuffle)
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.rank)
        kwargs = dict(
            dataset=dataset,
            batch_size=self.batch_size,
            sampler=sampler,
            shuffle=(shuffle and sampler is None),
            num_workers=self.num_workers,
            collate_fn=retrieval_collate_fn,
            drop_last=drop_last,
            pin_memory=self.pin_memory,
            worker_init_fn=self._worker_init_fn,
            generator=generator,
        )
        if self.num_workers > 0:
            kwargs["prefetch_factor"] = self.prefetch_factor
            kwargs["persistent_workers"] = self.persistent_workers
        return DataLoader(**kwargs)

    def train_dataloader(self) -> DataLoader:
        self.setup()
        return self._loader(self.train_data, shuffle=self.shuffle, drop_last=True)

    def val_dataloader(self) -> DataLoader:
        self.setup()
        return self._loader(self.val_data, shuffle=False, drop_last=False)

    def test_dataloader(self) -> DataLoader:
        self.setup()
        return self._loader(self.test_data, shuffle=False, drop_last=False)
