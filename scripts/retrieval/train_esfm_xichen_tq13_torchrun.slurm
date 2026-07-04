#!/bin/bash
#SBATCH --job-name=xichen_retrieval_tq13_tr
#SBATCH --nodes=1
#SBATCH --partition=zs
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --nodelist=gnode02
#SBATCH --cpus-per-task=16
#SBATCH --mem=500G
#SBATCH --output=slurmlogs/%x_%j.out
#SBATCH --error=slurmlogs/%x_%j.err
source ~/.bashrc
conda activate xichen_v1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=0
export NCCL_NSOCKS_PERTHREAD=2
export NCCL_SOCKET_NTHREADS=4
export NCCL_SOCKET_IFNAME=^lo,docker,virbr
export NCCL_ASYNC_ERROR_HANDLING=1
export PYTHONFAULTHANDLER=1
export HYDRA_FULL_ERROR=1
export OMP_NUM_THREADS=8
export MASTER_PORT=${MASTER_PORT:-29501}
mkdir -p slurmlogs logs checkpoints tensorboard
torchrun --standalone --nnodes=1 --nproc_per_node=2 --master_port=${MASTER_PORT} main.py \
  --config-name=train.yaml \
  datamodule=retrieval/esfm_atms_amsua_mhs_hrs4_gdas_tq13.yaml \
  model=retrieval/esfm_xichen_tq13.yaml \
  loss_fn=retrieval_tq.yaml \
  pipeline=retrieval/trainer.yaml \
  training=retrieval/esfm_atms_amsua_mhs_hrs4_gdas_tq13.yaml \
  paths=retrieval_public02.yaml \
  paths.obs_dir=/public02/data/Observation/observation_npy/ \
  paths.era5_dir=/public02/data/era5_np181x360_level13 \
  paths.scale_dir=/public02/data/era5_np181x360_level13/normalized_mean_std \
  training.device=cuda \
  training.precision.type=bf16 \
  model.model_size=base \
  datamodule.batch_size=2 \
  datamodule.num_workers=8 \
  datamodule.prefetch_factor=4 \
  task_name=esfm_xichen_retrieval_atms_amsua_mhs_hrs4_gdas_tq13
