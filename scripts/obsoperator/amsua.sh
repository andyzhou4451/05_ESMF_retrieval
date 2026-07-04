#!/bin/bash

# export TORCH_DISTRIBUTED_DEBUG=DETAIL
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export HYDRA_FULL_ERROR=1
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"
export NCCL_ASYNC_ERROR_HANDLING="${NCCL_ASYNC_ERROR_HANDLING:-1}"

if [[ -z "${MASTER_PORT:-}" ]]; then
  MASTER_PORT="$(python -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()')"
fi
export MASTER_PORT

python -m torch.distributed.run --nproc_per_node=2 \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    main.py \
    --config-name=train.yaml \
    datamodule=obsoperator/amsua.yaml \
    datamodule.batch_size=48 \
    datamodule.start_train_year=2010 \
    datamodule.debug=False \
    model=obsoperator/xichen_amsua_obsoperator.yaml \
    loss_fn=crps_gaussian.yaml \
    paths=default.yaml \
    hydra=default.yaml \
    pipeline=obsoperator/xichen_obsoperator.yaml \
    training=train_obsop.yaml \
    training.precision.type=bf16 \
    training.max_grad_norm=1.0 \
    training.epochs=60 \
    training.lr=5e-4 \
    training.pretrain_ckpt=logs/pretrain_xichen_state_forecast_20260526/runs/checkpoints/best.ckpt \
    training.resume_pretrain=True \
    task_name=train_amsua_obsop_20260610 \
    > slurmlogs/train_amsua_obsop_20260610.log 2>&1