# XiChen / ESFM Retrieval: H100 80GB Single-GPU Tuning Delivery

## Scope

This delivery adds a reproducible single-GPU H100 80GB training and tuning workflow for the ESFM-style XiChen retrieval task. The task remains ATMS + AMSU-A + MHS + HIRS4 + GDAS PREPBUFR to ERA5 13-level temperature and 13-level specific humidity retrieval, with output `[B, 26, 181, 360]`.

## Main changes

### Added files

- `configs/train_h100_80gb_single_gpu.yaml`
- `train.py`
- `scripts/h100_tuning_common.py`
- `scripts/tune_h100_single_gpu.py`
- `scripts/tune_hparams.py`
- `scripts/smoke_test_h100_config.py`
- `scripts/retrieval/train_h100_single_gpu.slurm`
- `tests/test_h100_single_gpu.py`
- `outputs/h100_tuning/*` CPU dry-run artifacts
- `outputs/logs/*` CPU dry-run logging artifacts

### Modified files

- `main.py`
- `src/datamodules/retrieval/esfm_retrieval_datamodule.py`
- `src/pipeline/retrieval/trainer.py`

## Single-GPU defaults

- `hardware.single_gpu: true`
- `hardware.device: cuda:0`
- `training.distributed: false`
- `training.device: cuda`
- `precision.amp_dtype: bf16`
- `precision.allow_tf32: true`
- `precision.matmul_precision: high`
- `precision.channels_last: true`
- `precision.compile: true`
- `precision.compile_mode: max-autotune`
- `datamodule.batch_size: 2`
- `datamodule.num_workers: 8`
- `datamodule.prefetch_factor: 4`
- `datamodule.pin_memory: true`
- `datamodule.persistent_workers: true`
- `optimizer.name: AdamW`
- `optimizer.lr: 3.0e-4`
- `optimizer.weight_decay: 5.0e-5`
- `optimizer.betas: [0.9, 0.95]`
- `scheduler.name: cosine`
- `scheduler.warmup_steps: 1000`
- `training.grad_clip_norm: 1.0`

These are safe starting defaults. The H100 tuning scripts overwrite them with measured values in `outputs/h100_tuning/recommended_config.yaml` after running on a real H100 node.

## Tuning scripts

### Batch / patch / precision / dataloader sweep

```bash
python scripts/tune_h100_single_gpu.py \
  --config configs/train_h100_80gb_single_gpu.yaml \
  --device cuda:0
```

Outputs:

- `outputs/h100_tuning/batch_size_sweep.csv`
- `outputs/h100_tuning/batch_size_sweep.json`
- `outputs/h100_tuning/recommended_config.yaml`
- `outputs/h100_tuning/summary.md`

### LR / weight decay / warmup / grad clip sweep

```bash
python scripts/tune_hparams.py \
  --config outputs/h100_tuning/recommended_config.yaml \
  --device cuda:0
```

Outputs:

- `outputs/h100_tuning/hparam_sweep.csv`
- `outputs/h100_tuning/hparam_sweep.json`
- `outputs/h100_tuning/hparam_summary.md`
- updated `outputs/h100_tuning/recommended_config.yaml`

### Smoke test

```bash
python scripts/smoke_test_h100_config.py \
  --config configs/train_h100_80gb_single_gpu.yaml \
  --device cuda:0 \
  --max_steps 5
```

Outputs:

- `outputs/logs/performance.jsonl`
- `outputs/logs/epoch_metrics.jsonl`
- `outputs/logs/recommended_config.yaml`

### Final training

```bash
python train.py \
  --config configs/train_h100_80gb_single_gpu.yaml \
  --device cuda:0
```

After tuning:

```bash
python train.py \
  --config outputs/h100_tuning/recommended_config.yaml \
  --device cuda:0
```

## Dry-run note

The included `outputs/h100_tuning/*` and `outputs/logs/*` were generated in a CPU-only ChatGPT container with `--dry-run`. They validate code paths and output schemas, but they are not real H100 performance numbers. Run the same commands on the H100 node without `--dry-run` to produce real batch-size, memory, and throughput recommendations.

## Validation

The following checks passed in the CPU-only container:

- `python -m compileall -q main.py train.py src tools scripts tests`
- `bash -n scripts/retrieval/train_h100_single_gpu.slurm`
- `bash -n` for all `scripts/*.sh` and `scripts/*.slurm`
- `python -m pytest -q tests/test_h100_single_gpu.py` with 3 tests passing
- CPU dry-run batch sweep
- CPU dry-run hparam sweep
- CPU dry-run smoke test

## Required real-node confirmation

- Run `tools/check_retrieval_data.py` on `/public02`.
- Run `scripts/tune_h100_single_gpu.py` on a real H100 80GB node.
- Verify `outputs/h100_tuning/summary.md` reports GPU name as H100 and non-zero CUDA memory.
- Confirm no NaN/Inf and no OOM in `batch_size_sweep.csv` and `hparam_sweep.csv`.
- Confirm final training writes `outputs/logs/performance.jsonl`, `outputs/logs/epoch_metrics.jsonl`, `logs/metrics.csv`, `checkpoints/last.ckpt`, and `checkpoints/best.ckpt`.
