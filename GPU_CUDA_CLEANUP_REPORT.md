# XiChen ESFM Retrieval GPU/CUDA Cleanup Report

## Scope

This pass rechecked the latest H100-optimized project and cleaned remaining NPU-oriented defaults, launch scripts, and import hazards. The retrieval task remains ATMS + AMSU-A + MHS + HIRS4 + GDAS PREPBUFR -> ERA5 13-level T/Q profile retrieval with output `[B, 26, 181, 360]`.

## Main fixes

1. Changed all Hydra training config defaults from `device: "npu"` to `device: cuda`.
2. Added device alias normalization in `src/utils/device.py`, so `gpu`, `cuda`, `cuda:0`, and `h100` resolve to `cuda`.
3. Changed `main.py` default accelerator from NPU to CUDA and made it use the normalizer.
4. Changed inference CLI defaults from `--device npu` to `--device cuda`.
5. Made `inference/utils/data_utils.py` tolerate environments without `torch_npu`.
6. Replaced script-level `PYTORCH_NPU_ALLOC_CONF`, `ASCEND_RT_VISIBLE_DEVICES`, and `HCCL_*` settings with CUDA/NCCL equivalents.
7. Fixed `scripts/tmux.sh`, which used to be a note file with invalid shell syntax.
8. Added missing common dependencies to `requirements_h100.txt`, `environment_h100.yml`, and `setup.py`: `click`, `dask`, `python-dateutil`, `scipy`, `einops`, `timm`, `xarray`, `seaborn`.
9. Left NPU code branches only as backward-compatible branches; they are no longer defaults or required for CUDA/H100 use.

## Validation performed

```bash
python -m compileall -q main.py src tools inference
```

Result: OK.

```bash
for f in $(find scripts -type f \( -name '*.sh' -o -name '*.slurm' \)); do bash -n "$f"; done
```

Result: OK.

```bash
python tools/smoke_retrieval_forward.py \
  --device cpu \
  --height 8 \
  --width 8 \
  --batch-size 1 \
  --time-steps 1 \
  --channels 1 \
  --embed-dim 16 \
  --tokens-per-sensor 1
```

Result: `OK pred_shape=(1, 26, 8, 8) ... device=cpu`.

## Changed files

See `gpu_cuda_changed_files.txt` for the exact list. The unified patch is `xichen_gpu_cuda_cleanup.patch`, and the overlay zip is `xichen_gpu_cuda_cleanup_overlay.zip`.
