# -*- coding: utf-8 -*-
"""
设备与 PyTorch 运行时工具。

本项目现在以 NVIDIA GPU/CUDA 为默认运行目标，同时保留少量 NPU 分支，
用于兼容原 XiChen 代码中尚未迁移的历史任务。所有训练配置里的 ``gpu``
都会在这里规范化为 PyTorch 真实设备名 ``cuda``，避免用户把设备参数写成
``gpu`` 后被误判为 CPU 或未知设备。
"""
from __future__ import annotations

import importlib.util
import os
import random
from typing import Any, Mapping, Literal, Optional

import numpy as np
import torch

DeviceType = Literal["cuda", "npu", "cpu"]


def normalize_device_type(device_type: str | torch.device | None, *, allow_cpu: bool = True) -> DeviceType:
    """把配置中的设备别名规范化为 PyTorch 可识别的设备类型。

    支持 ``cuda`` / ``gpu`` / ``nvidia`` / ``cuda:0`` 等写法统一映射到
    ``cuda``；保留 ``npu`` 兼容分支；当 ``allow_cpu=True`` 时允许显式
    ``cpu`` 用于本地语法检查和 smoke test。
    """
    if device_type is None:
        return "cuda" if torch.cuda.is_available() else ("cpu" if allow_cpu else "cuda")
    text = str(device_type).strip().lower()
    if text.startswith("cuda") or text in {"gpu", "gpus", "nvidia", "h100"}:
        return "cuda"
    if text.startswith("npu") or text in {"ascend", "ascend910"}:
        return "npu"
    if text.startswith("cpu") and allow_cpu:
        return "cpu"
    raise ValueError(f"Unsupported device_type={device_type!r}; use 'cuda' or alias 'gpu'.")


def is_npu_available() -> bool:
    """检测 ``torch_npu`` 是否安装且 NPU 是否可用。"""
    spec = importlib.util.find_spec("torch_npu")
    if spec is None:
        return False
    try:
        import torch_npu
        return bool(torch_npu.is_available())
    except (ImportError, AttributeError):
        return False


def get_device_type() -> Literal["cuda", "npu"]:
    """自动选择可用加速器；H100 项目优先 CUDA，其次才是历史 NPU。"""
    if torch.cuda.is_available():
        return "cuda"
    if is_npu_available():
        return "npu"
    raise RuntimeError("No accelerator available: CUDA is unavailable and torch-npu is not available.")


def init_distributed(device_type: str, local_rank: int) -> None:
    """初始化 DDP/NCCL 进程组，并把当前进程绑定到本地 GPU。"""
    device_type = normalize_device_type(device_type, allow_cpu=False)
    if device_type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("training.device=cuda/gpu but torch.cuda.is_available() is False.")
        if local_rank >= torch.cuda.device_count():
            raise RuntimeError(
                f"LOCAL_RANK={local_rank} but only {torch.cuda.device_count()} CUDA device(s) are visible. "
                "Check CUDA_VISIBLE_DEVICES, Slurm --gres, and torchrun/srun process count."
            )
        torch.cuda.set_device(local_rank)
        backend = "nccl"
    elif device_type == "npu":
        import torch_npu
        from torch_npu.distributed import is_hccl_available

        if not is_hccl_available():
            raise RuntimeError(
                "HCCL not available. Please check CANN, HCCL driver and torch-npu/CANN version match."
            )
        torch.npu.set_device(local_rank)
        backend = "hccl"
    else:
        raise ValueError(f"Unsupported distributed device_type={device_type!r}")

    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend=backend, init_method="env://")


def get_grad_scaler(device_type: str, enabled: bool = True):
    """按设备返回 AMP GradScaler；bf16 训练会在调用侧禁用 scaler。"""
    if not enabled:
        return None
    device_type = normalize_device_type(device_type)
    if device_type == "cuda":
        try:
            return torch.amp.GradScaler("cuda")
        except Exception:
            return torch.cuda.amp.GradScaler()
    if device_type == "npu":
        return torch.npu.amp.GradScaler()
    return None


def autocast(device_type: str, dtype: torch.dtype = torch.bfloat16):
    """返回 CUDA/NPU/CPU autocast 上下文。"""
    device_type = normalize_device_type(device_type)
    if device_type == "cuda":
        return torch.autocast(device_type="cuda", dtype=dtype)
    if device_type == "npu":
        return torch.npu.amp.autocast(dtype=dtype)
    return torch.autocast(device_type="cpu", dtype=dtype) if dtype == torch.bfloat16 else torch.no_grad()


def manual_seed(device_type: str, seed: int, deterministic: bool = False) -> None:
    """设置 Python/NumPy/PyTorch 随机种子，DDP 每个 rank 可传入不同种子。"""
    device_type = normalize_device_type(device_type)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    elif device_type == "npu":
        torch.npu.manual_seed(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def get_device(device_type: str, local_rank: int = 0) -> torch.device:
    """根据设备类型和本地 rank 返回 ``torch.device``。"""
    device_type = normalize_device_type(device_type)
    if device_type == "cuda":
        return torch.device(f"cuda:{local_rank}")
    if device_type == "npu":
        return torch.device(f"npu:{local_rank}")
    return torch.device("cpu")


def destroy_process_group() -> None:
    """安全销毁已初始化的分布式进程组。"""
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def _cfg_get(cfg: Optional[Mapping[str, Any]], key: str, default: Any) -> Any:
    """兼容 dict 与 OmegaConf DictConfig 的轻量读取函数。"""
    if cfg is None:
        return default
    if hasattr(cfg, "get"):
        return cfg.get(key, default)
    return default


def configure_torch_runtime(training_cfg: Optional[Mapping[str, Any]] = None, log: Any = None) -> None:
    """配置 CUDA/H100 友好的 PyTorch 全局运行时选项。"""
    deterministic = bool(_cfg_get(training_cfg, "deterministic", False))
    allow_tf32 = bool(_cfg_get(training_cfg, "allow_tf32", True))
    cudnn_benchmark = bool(_cfg_get(training_cfg, "cudnn_benchmark", not deterministic))
    matmul_precision = str(_cfg_get(training_cfg, "float32_matmul_precision", "high"))

    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision(matmul_precision)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        torch.backends.cudnn.benchmark = cudnn_benchmark
        torch.backends.cudnn.deterministic = deterministic
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    if log is not None:
        log.info(
            "Torch runtime: allow_tf32=%s, cudnn_benchmark=%s, deterministic=%s, matmul_precision=%s",
            allow_tf32,
            cudnn_benchmark,
            deterministic,
            matmul_precision,
        )
