# -*- coding: utf-8 -*-
"""XiChen/ESFM 检索任务训练入口。"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

try:
    import pyrootutils
    root = pyrootutils.setup_root(__file__, dotenv=True, pythonpath=True)
except ImportError:
    root = Path(__file__).resolve().parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

import hydra
from omegaconf import DictConfig

try:
    import torch_npu  # noqa: F401
    import torch_npu.distributed  # noqa: F401
except ImportError:
    pass

from src.utils import setup_logger
from src.utils.device import configure_torch_runtime, get_device, init_distributed, manual_seed, normalize_device_type
from src.utils.tqdm_logger import patch_tqdm_for_logger


def setup_slurm_distributed_env() -> None:
    """把 ``srun`` 暴露的 SLURM_* 变量转换为 PyTorch DDP 的 env:// 变量。"""
    if "SLURM_PROCID" not in os.environ:
        return
    os.environ.setdefault("RANK", os.environ.get("SLURM_PROCID", "0"))
    os.environ.setdefault("LOCAL_RANK", os.environ.get("SLURM_LOCALID", "0"))
    os.environ.setdefault("WORLD_SIZE", os.environ.get("SLURM_NTASKS", "1"))
    os.environ.setdefault("MASTER_PORT", os.environ.get("MASTER_PORT", "29501"))
    if int(os.environ.get("WORLD_SIZE", "1")) <= 1 or "MASTER_ADDR" in os.environ:
        return
    nodelist = os.environ.get("SLURM_NODELIST") or os.environ.get("SLURM_JOB_NODELIST")
    if not nodelist:
        os.environ["MASTER_ADDR"] = socket.gethostname()
        return
    try:
        out = subprocess.check_output(["scontrol", "show", "hostnames", nodelist], text=True)
        os.environ["MASTER_ADDR"] = out.splitlines()[0].strip()
    except Exception:
        os.environ["MASTER_ADDR"] = socket.gethostname()


def _ensure_output_dirs(config: DictConfig) -> None:
    """提前创建日志、checkpoint、TensorBoard 等目录，避免多进程竞态报错。"""
    root_dir = Path(str(config.paths.get("root_dir", ".")))
    for path in (
        root_dir / "logs",
        root_dir / "slurmlogs",
        root_dir / "checkpoints",
        root_dir / "tensorboard",
        Path(str(config.paths.get("log_dir", root_dir / "tensorboard"))),
        Path(str(config.paths.get("output_dir", root_dir))) / "checkpoints",
    ):
        path.mkdir(parents=True, exist_ok=True)


@hydra.main(version_base=None, config_path="configs", config_name="train.yaml")
def main(config: DictConfig) -> None:
    """Hydra 主入口：初始化 DDP、DataModule、Trainer 并启动训练。"""
    setup_slurm_distributed_env()
    hardware_cfg = config.get("hardware", {})
    training_cfg = config.get("training", {})
    raw_world_size = int(os.environ.get("WORLD_SIZE", "1"))
    explicit_distributed = bool(
        config.get("distributed", False)
        or training_cfg.get("distributed", False)
        or hardware_cfg.get("distributed", False)
    )
    single_gpu = bool(hardware_cfg.get("single_gpu", training_cfg.get("single_gpu", not explicit_distributed)))
    if raw_world_size > 1 and not explicit_distributed:
        raise RuntimeError(
            "Detected WORLD_SIZE>1, but distributed training is disabled by config. "
            "For single H100 training, run `python train.py --config configs/train_h100_80gb_single_gpu.yaml --device cuda:0` "
            "or `python main.py --config-name=train_h100_80gb_single_gpu.yaml`. "
            "For multi-GPU training, set `training.distributed=true hardware.single_gpu=false`."
        )
    if single_gpu and raw_world_size > 1:
        raise RuntimeError(
            "hardware.single_gpu=true but the job was launched with multiple processes. "
            "Use one Slurm task / one Python process for single-GPU H100 tuning."
        )

    local_rank = int(os.environ.get("LOCAL_RANK", "0")) if explicit_distributed else 0
    global_rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))) if explicit_distributed else 0
    world_size = raw_world_size if explicit_distributed else 1
    is_main = global_rank == 0
    device_cfg = str(hardware_cfg.get("device", config.get("device", training_cfg.get("device", "cuda"))))
    if single_gpu and device_cfg.startswith("cuda:"):
        try:
            local_rank = int(device_cfg.split(":", 1)[1])
        except ValueError:
            local_rank = 0
    device_type = normalize_device_type(device_cfg, allow_cpu=False)

    task_name = str(config.get("task_name", "debug"))
    log_dir = str(config.paths.get("log_dir", "logs/tensorboard"))
    output_dir = str(config.paths.get("output_dir", "logs/output"))
    log_file = os.path.join(log_dir, f"{task_name}.log") if is_main else None
    log = setup_logger(rank=global_rank, log_file=log_file)
    patch_tqdm_for_logger(log)
    if is_main:
        _ensure_output_dirs(config)
        log.info("=" * 80)
        log.info("XiChen ESFM Retrieval Training")
        log.info("Device=%s | global_rank=%d | local_rank=%d | world_size=%d", device_type.upper(), global_rank, local_rank, world_size)
        log.info("=" * 80)

    configure_torch_runtime(config.training, log=log if is_main else None)

    if world_size > 1:
        init_distributed(device_type, local_rank)
        if is_main:
            log.info("Distributed training initialized with %d process(es).", world_size)

    device = get_device(device_type, local_rank)
    base_seed = int(config.get("seed", config.training.get("seed", 1024)))
    manual_seed(device_type, base_seed + global_rank, deterministic=bool(config.training.get("deterministic", False)))

    if is_main:
        log.info("Initializing datamodule")
    datamodule = hydra.utils.instantiate(
        config.datamodule,
        distributed=explicit_distributed and (world_size > 1),
        num_replicas=world_size,
        rank=global_rank,
        _recursive_=False,
    )
    train_loader = datamodule.train_dataloader()
    val_loader = datamodule.val_dataloader()

    if is_main:
        log.info("Initializing trainer")
    trainer = hydra.utils.instantiate(
        config.pipeline,
        config=config,
        device=device,
        local_rank=local_rank,
        world_size=world_size,
        is_main=is_main,
        output_dir=output_dir,
        log_dir=log_dir,
        log=log,
        _recursive_=False,
    )

    if is_main:
        log.info(
            "Training config: epochs=%s, lr=%s, per_gpu_batch_size=%s, num_workers=%s",
            config.training.get("epochs"),
            config.training.get("lr"),
            config.datamodule.get("batch_size", 1),
            config.datamodule.get("num_workers", 0),
        )

    try:
        trainer.fit(train_loader=train_loader, val_loader=val_loader)
    finally:
        trainer.cleanup()
    if is_main:
        log.info("Training completed")


if __name__ == "__main__":
    main()
