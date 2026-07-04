#!/bin/bash
set -euo pipefail
export HYDRA_FULL_ERROR=1
mkdir -p logs checkpoints tensorboard
python main.py \
  --config-name=train.yaml \
  datamodule=retrieval/esfm_atms_amsua_mhs_hrs4_gdas_tq13.yaml \
  model=retrieval/esfm_xichen_tq13.yaml \
  loss_fn=retrieval_tq.yaml \
  pipeline=retrieval/trainer.yaml \
  training=retrieval/esfm_atms_amsua_mhs_hrs4_gdas_tq13.yaml \
  paths=retrieval_public02.yaml \
  debug=true \
  model.model_size=tiny \
  datamodule.batch_size=1 \
  datamodule.num_workers=0 \
  training.epochs=1 \
  training.limit_train_batches=2 \
  training.limit_val_batches=2 \
  training.device=cuda \
  task_name=debug_esfm_xichen_retrieval_tq13
