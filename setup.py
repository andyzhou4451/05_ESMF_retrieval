#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Package metadata for editable XiChen/ESFM training installs."""
from setuptools import find_packages, setup

setup(
    name="xichen-esfm-retrieval",
    version="1.0.0",
    description="ESFM-style ATMS/AMSUA/MHS/HIRS4/GDAS to ERA5 T/Q retrieval training project",
    author="XiChen ESFM Retrieval Team",
    packages=find_packages(),
    install_requires=[
        "torch>=2.1",
        "numpy>=1.23",
        "hydra-core>=1.3",
        "omegaconf>=2.3",
        "pyrootutils>=1.0",
        "tensorboard>=2.12",
        "tqdm>=4.64",
        "click>=8.0",
        "dask>=2023.1",
        "python-dateutil>=2.8",
        "scipy>=1.10",
        "einops>=0.6",
        "timm>=0.9",
        "xarray>=2023.1",
        "seaborn>=0.12",
    ],
)
