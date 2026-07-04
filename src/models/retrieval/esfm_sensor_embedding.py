# -*- coding: utf-8 -*-
"""Sensor/modality embeddings for ESFM-style retrieval."""
from __future__ import annotations

from typing import Mapping, Sequence

import torch
import torch.nn as nn


class ESFMSensorEmbedding(nn.Module):
    def __init__(self, sensors: Sequence[str], embed_dim: int) -> None:
        super().__init__()
        self.sensor_to_id = {str(s): i for i, s in enumerate(sensors)}
        self.embedding = nn.Embedding(len(self.sensor_to_id), int(embed_dim))
        nn.init.trunc_normal_(self.embedding.weight, std=0.02)

    def id_for(self, sensor: str) -> int:
        if sensor not in self.sensor_to_id:
            raise KeyError(f"Unknown sensor {sensor!r}; known sensors={list(self.sensor_to_id)}")
        return self.sensor_to_id[sensor]

    def forward(self, sensor: str, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        idx = torch.tensor([self.id_for(sensor)], dtype=torch.long, device=device)
        return self.embedding(idx).to(dtype=dtype).view(1, 1, -1, 1, 1)
