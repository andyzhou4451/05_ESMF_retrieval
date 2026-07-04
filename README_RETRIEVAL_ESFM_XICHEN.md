# ESFM-style XiChen multi-source T/Q profile retrieval

This patch adds a retrieval task that keeps XiChen's existing forecast, obsoperator and assimilate tasks intact, while adding a new ESFM-style path:

```text
ATMS + AMSU-A + MHS + HIRS4 + GDAS_prebufr_corrected_npy_1.0deg
        -> heterogeneous variable tokenization + missing-mask fusion
        -> 3D Aurora/ESFM-style UNet backbone
        -> ERA5 13-level temperature + 13-level specific-humidity retrieval
```

The model output is **not** a rollout forecast.  It is a single-time retrieval tensor with either:

```text
[B, 26, 181, 360]
```

or, if `model.output_layout=profile`,

```text
[B, 2, 13, 181, 360]
```

For the default channel layout, channels `0..12` are temperature at pressure levels `[50,100,150,200,250,300,400,500,600,700,850,925,1000]` hPa and channels `13..25` are specific humidity at the same levels.

## What is added

New code:

```text
src/datamodules/retrieval/esfm_retrieval_dataset.py
src/datamodules/retrieval/esfm_retrieval_datamodule.py
src/models/retrieval/esfm_variable_tokenizer.py
src/models/retrieval/esfm_sensor_embedding.py
src/models/retrieval/esfm_masked_encoder.py
src/models/retrieval/esfm_swin_unet_backbone.py
src/models/retrieval/esfm_retrieval_head.py
src/models/retrieval/esfm_xichen_retrieval.py
src/losses/retrieval_tq_loss.py
src/metrics/retrieval_tq_metrics.py
src/pipeline/retrieval/trainer.py
tools/check_retrieval_data.py
tools/generate_tq13_mean_std.py
tools/evaluate_retrieval_tq13.py
tools/infer_retrieval_tq13.py
```

New Hydra configs:

```text
configs/datamodule/retrieval/esfm_atms_amsua_mhs_hrs4_gdas_tq13.yaml
configs/model/retrieval/esfm_xichen_tq13.yaml
configs/pipeline/retrieval/trainer.yaml
configs/training/retrieval/esfm_atms_amsua_mhs_hrs4_gdas_tq13.yaml
configs/loss_fn/retrieval_tq.yaml
configs/paths/retrieval_public02.yaml
```

New scripts:

```text
scripts/retrieval/train_esfm_xichen_tq13.slurm
scripts/retrieval/debug_esfm_xichen_tq13.sh
```

Two small existing-file changes are required:

```text
main.py              # reads training.device and passes log_dir to BaseTrainer
configs/train.yaml  # adds top-level debug: false so debug=true override works
```

## ESFM design mapping

The implementation keeps the ESFM ideas that matter for this retrieval task:

* **Individual variable tokenization**: every sensor channel is patch-tokenized independently with shared patch weights and variable embeddings.
* **Missing-value handling**: each variable patch carries an observability mask; patches with too little valid data are replaced with a learnable NaN token.
* **Sensor/modality embeddings**: ATMS, AMSUA, MHS, HIRS4 and GDAS PREPBUFR tokens get separate sensor embeddings.
* **Variable axial attention**: tokens are mixed along the variable/source axis before the backbone.
* **Perceiver reduction**: arbitrary numbers of observed variables/channels are reduced to a fixed number of latent variables.
* **3D ESFM/Aurora-style backbone**: latent variables × latitude × longitude are processed by a 3D encoder/decoder with skip connections.  The module is intentionally lightweight enough for two GPUs; the public interface preserves `depths`, `patch_size`, `window_size`, and `model_size` so it can later be replaced by the full official ESFM/Aurora Swin3D backbone.
* **Retrieval head**: the decoder only emits the 26 T/Q channels.  It does not emit z, u, v, msl, t2m, u10, v10, tcwv, sst, sic, precipitation, or other forecast variables.

## Data paths

The retrieval path config is:

```yaml
paths:
  obs_dir: /public02/data/Observation/observation_npy/
  era5_dir: /public02/data/era5_np181x360_level13
  era5_lr_dir: /public02/data/era5_np181x360_level13
  scale_dir: /public02/data/era5_np181x360_level13/normalized_mean_std
```

The dataloader accepts these sensor aliases:

```python
{
  "atms": "atms",
  "amsu-a": "amsua", "amsua": "amsua",
  "mhs": "mhs",
  "hirs": "hrs4", "hirs4": "hrs4", "hrs4": "hrs4",
  "gdas_prebufr": "gdas_prebufr",
  "gdas_prepbufr": "gdas_prebufr",
  "prepbufr": "gdas_prebufr",
  "prebufr": "gdas_prebufr",
  "GDAS_prebufr_corrected_npy_1.0deg": "gdas_prebufr",
}
```

`satwnd` and `ascat` are rejected by the retrieval dataset for this task.

## Data check

Run this before training:

```bash
python tools/check_retrieval_data.py \
  --obs_dir /public02/data/Observation/observation_npy/ \
  --era5_dir /public02/data/era5_np181x360_level13 \
  --sensors atms amsua mhs hrs4 gdas_prebufr
```

The script prints file counts, sample time ranges, shapes, channel counts, field names/keys found in actual files, missing ratios, lat/lon ranges when fields exist, GDAS variable/pressure/height summaries when present, ERA5 shapes, expected T/Q pressure levels, and a sampled observation-to-ERA5 match rate.

## Mean/std generation

The datamodule requires T/Q target normalization.  If `normalized_mean_std` does not contain `retrieval_tq13_mean.npy` and `retrieval_tq13_std.npy`, or `normalize_mean.npz` / `normalize_std.npz` with all 26 target keys, it raises a clear error.

Generate statistics with:

```bash
python tools/generate_tq13_mean_std.py \
  --era5_dir /public02/data/era5_np181x360_level13 \
  --scale_dir /public02/data/era5_np181x360_level13/normalized_mean_std \
  --start_year 2016 \
  --end_year 2023 \
  --dt_hours 6
```

## Debug training

```bash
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
```

## 2-GPU training

```bash
torchrun \
  --nproc_per_node=2 \
  --master_port=${MASTER_PORT:-29501} \
  main.py \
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
  task_name=esfm_xichen_retrieval_atms_amsua_mhs_hrs4_gdas_tq13
```

## SLURM

```bash
sbatch scripts/retrieval/train_esfm_xichen_tq13.slurm
```

The SLURM script fixes the malformed directives from the original template and exports safe NCCL debug/fallback environment variables.

## Pretrained weights

The default is from-scratch training:

```yaml
pretrained:
  mode: none
  path: null
```

Optional modes:

```yaml
pretrained:
  mode: load_backbone
  path: /path/to/esfm_or_xichen.ckpt
  strict: false
  freeze_backbone: false
```

or:

```yaml
pretrained:
  mode: load_full_then_replace_head
  path: /path/to/checkpoint.ckpt
  strict: false
```

`load_backbone` only loads tokenizer, sensor embedding, fusion encoder and backbone keys.  `load_full_then_replace_head` loads all compatible keys except `retrieval_head.*`, so the 26-channel T/Q head remains randomly initialized.

## Outputs and logs

Training writes:

```text
logs/metrics.csv
checkpoints/last.ckpt
checkpoints/best.ckpt
tensorboard/<task_name>/
```

Hydra also writes its run folder according to the active Hydra config.

## Evaluation and inference

For saved arrays:

```bash
python tools/evaluate_retrieval_tq13.py \
  --pred logs/retrieval_predictions.npy \
  --target logs/retrieval_targets.npy \
  --output logs/retrieval_eval_metrics.json
```

For model inference, use a fully resolved Hydra config saved by a training run, for example `.hydra/config.yaml`:

```bash
python tools/infer_retrieval_tq13.py \
  --config outputs/<run>/.hydra/config.yaml \
  --checkpoint checkpoints/best.ckpt \
  --output logs/retrieval_predictions.npy \
  --split test
```

## Common issues

* **Missing target normalization**: run `tools/generate_tq13_mean_std.py`.
* **No target files found**: this retrieval dataloader supports both `YYYY/YYYY-MM-DD/HH:MM:SS.npy` and the actual per-variable layout `YYYY/YYYY-MM-DD/HH:MM:SS-t-1000.npy`. If the first available file is not on the configured `dt_data` schedule, it falls back to discovering complete T/Q target times from the ERA5 tree. Run `python tools/check_retrieval_data.py --obs_dir /public02/data/Observation/observation_npy/ --era5_dir /public02/data/era5_np181x360_level13 --sensors atms amsua mhs hrs4 gdas_prebufr` to print the sampled `sample_tq13_stack_shape`.
* **Sensor channel count fallback C=1**: run `tools/check_retrieval_data.py`; if the sensor files are absent for the scanned years, set `datamodule.sensor_channels.<sensor>=C` manually.
* **Out of memory**: start with `model.model_size=tiny`, `datamodule.batch_size=1`, and increase `training.gradient_accumulation_steps`.  `base` is the default; `esfm_like` is intentionally large and may need smaller batches or more GPUs.
* **Future observations accidentally used**: the dataset raises if `lookahead=false` and `obs_window.end_hours>0`.
* **satwnd/ascat accidentally included**: the dataset raises immediately; this retrieval task only uses ATMS, AMSUA, MHS, HIRS4 and GDAS PREPBUFR.
