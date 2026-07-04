# XiChen ESFM Retrieval H100 工程审计与交付报告
## 一、项目理解
- 项目类型：PyTorch + Hydra 训练工程，新增 retrieval 任务，同时保留 forecast / obsoperator / assimilate 原任务。
- 主入口：`main.py`；核心配置入口：`configs/train.yaml`；retrieval 入口配置位于 `configs/datamodule/retrieval/`、`configs/model/retrieval/`、`configs/training/retrieval/`、`configs/pipeline/retrieval/`。
- 数据路径：观测 `/public02/data/Observation/observation_npy/`；ERA5 标签 `/public02/data/era5_np181x360_level13`；统计量 `/public02/data/era5_np181x360_level13/normalized_mean_std`。
- 输出：`[B, 26, 181, 360]`，前 13 通道为温度，后 13 通道为比湿，压力层为 `[50,100,150,200,250,300,400,500,600,700,850,925,1000]`。

## 二、问题总览表
| 文件 | 问题 | 严重程度 | 修改方案 |
|---|---:|---:|---|
| main.py | Hydra instantiate trainer 使用 `cfg=config`，与 BaseTrainer 的 `config` 参数不匹配 | 高 | 改为 `config=config`；补充 pyrootutils 缺失 fallback；用 global RANK 判断 rank0。 |
| main.py | srun 启动时需要 SLURM_* 到 PyTorch DDP 环境变量映射 | 高 | 保留并强化 `setup_slurm_distributed_env()`，自动设置 RANK/LOCAL_RANK/WORLD_SIZE/MASTER_ADDR/MASTER_PORT。 |
| src/utils/device.py | 缺少 H100 runtime 开关，bf16/TF32/cuDNN benchmark 未集中管理 | 中 | 新增 `configure_torch_runtime()`；允许配置 allow_tf32、cudnn_benchmark、matmul_precision、deterministic。 |
| src/pipeline/base/trainer.py | bf16 仍创建 GradScaler，增加无意义开销 | 中 | bf16 下关闭 scaler；fp16 才启用 scaler。 |
| src/pipeline/base/trainer.py | DDP 默认 `find_unused_parameters=True` 影响性能 | 中 | 默认 false，并加入 gradient_as_bucket_view、bucket_cap_mb、static_graph 配置。 |
| src/pipeline/retrieval/trainer.py | 训练/验证每个 batch 多次 `.item()` 导致 CPU-GPU 同步 | 高 | 改为 GPU tensor 累加，epoch 结束后一次 all_reduce 和 item。 |
| src/pipeline/retrieval/trainer.py | DDP 验证指标只统计 rank0 shard | 高 | loss 和 metrics 跨 rank all_reduce，rank0 写全局平均。 |
| src/pipeline/retrieval/trainer.py | 梯度累积尾 batch 可能不 optimizer.step | 中 | 加入 `is_last_step`，确保尾步执行 optimizer step。 |
| src/datamodules/retrieval/esfm_retrieval_datamodule.py | worker 随机种子未区分 rank | 低 | worker_seed 加入 rank 偏移；DataLoader generator 按 rank 设置。 |
| configs/training/retrieval/*.yaml | H100/2GPU 性能参数不完整 | 中 | 加入 DDP bucket、TF32、compile、bf16、gradient_accumulation 等配置。 |
| scripts/retrieval/train_esfm_xichen_tq13.slurm | `NCCL_P2P_DISABLE=1` 会降低单节点多 GPU 通信性能 | 高 | 改为 `NCCL_P2P_DISABLE=0`；保留 `NCCL_IB_DISABLE=1` 作为单节点安全默认。 |
| setup.py | 依赖写成 `pytorch`，不是常用 pip 包名 | 中 | 改成 `torch>=2.1` 等；新增 `requirements_h100.txt` 和 `environment_h100.yml`。 |

## 三、性能优化总览表
| 优化点 | 作用 | 风险 | 验证方式 |
|---|---|---|---|
| DDP + DistributedSampler | 双 H100 每卡一个进程，数据分片不重复 | 配置 world_size/rank 错误会卡住 | 日志出现 world_size=2；nvidia-smi 两卡有进程 |
| bf16 autocast | H100 Tensor Core 友好，稳定性优于 fp16 | 个别算子可能回退 fp32 | 日志确认 precision bf16；观察 loss 非 NaN |
| TF32 | FP32 matmul/conv 吞吐提升 | 严格可复现实验需关闭 | 日志显示 allow_tf32=True；step time 下降 |
| DDP gradient_as_bucket_view | 减少梯度 bucket 额外拷贝和峰值显存 | 极少数自定义 optimizer 不兼容 | 训练 1 epoch 无 DDP 报错 |
| 跨 rank 指标聚合 | val/loss、metrics 真实全局平均 | all_reduce rank 不一致会卡住 | 所有 rank 都进入 validate；NCCL INFO 正常 |
| 减少 `.item()` | 减少 CPU-GPU 同步，提高吞吐 | 日志粒度降低到 epoch | profile 中 CPU sync 减少 |
| DataLoader num_workers=8/prefetch=4/persistent | 提升 I/O 吞吐 | 共享文件系统压力增加 | nvidia-smi GPU util 提升；iostat/日志检查 |
| torch.compile 可选 | PyTorch 2.x 可融合图、降低 Python overhead | Hydra dict 输入可能 graph break；编译首轮慢 | 短跑 `training.compile.enabled=true` 对比 step time |

## 四、修改后的完整项目文件树

```text
.gitignore
.prettierrc
AGENTS.md
CLAUDE.md
README.md
README_RETRIEVAL_ESFM_XICHEN.md
configs/datamodule/assimilate/random_bg/atms.yaml
configs/datamodule/assimilate/random_bg/atms_amsua_mhs_hrs4_prepbufr_satwnd_ascat.yaml
configs/datamodule/assimilate/random_bg/atms_amsua_mhs_prepbufr_satwnd_ascat.yaml
configs/datamodule/compression/xichenae_lr.yaml
configs/datamodule/forecast/xichen_state_forecast.yaml
configs/datamodule/forecast/xichen_state_forecast_obconstraint.yaml
configs/datamodule/obsoperator/amsua.yaml
configs/datamodule/obsoperator/atms.yaml
configs/datamodule/obsoperator/hrs4.yaml
configs/datamodule/obsoperator/mhs.yaml
configs/datamodule/retrieval/esfm_atms_amsua_mhs_hrs4_gdas_tq13.yaml
configs/hydra/default.yaml
configs/loss_fn/crps_gaussian.yaml
configs/loss_fn/l1.yaml
configs/loss_fn/retrieval_tq.yaml
configs/model/assimilate/random_bg/atms.yaml
configs/model/assimilate/random_bg/cascade/atms.yaml
configs/model/assimilate/random_bg/multimodal/atms_amsua_mhs_hrs4_prepbufr_satwnd_ascat.yaml
configs/model/assimilate/random_bg/multimodal/atms_amsua_mhs_prepbufr_satwnd_ascat.yaml
configs/model/compression/xichenae_lr.yaml
configs/model/forecast/default.yaml
configs/model/forecast/xichen_state_forecast.yaml
configs/model/obsoperator/xichen_amsua_obsoperator.yaml
configs/model/obsoperator/xichen_atms_obsoperator.yaml
configs/model/obsoperator/xichen_hrs4_obsoperator.yaml
configs/model/obsoperator/xichen_mhs_obsoperator.yaml
configs/model/retrieval/esfm_xichen_tq13.yaml
configs/paths/default.yaml
configs/paths/retrieval_public02.yaml
configs/pipeline/assimilate/cascade/random_bg_trainer.yaml
configs/pipeline/assimilate/multimodal/random_bg_trainer.yaml
configs/pipeline/compression/xichenae.yaml
configs/pipeline/forecast/xichen_state_forecast.yaml
configs/pipeline/forecast/xichen_state_forecast_obconstraint.yaml
configs/pipeline/obsoperator/xichen_obsoperator.yaml
configs/pipeline/retrieval/trainer.yaml
configs/train.yaml
configs/training/cascade_da/random_bg_atms.yaml
configs/training/compression/train_compression.yaml
configs/training/default.yaml
configs/training/forecast/finetune_forecast.yaml
configs/training/forecast/pretrain_forecast.yaml
configs/training/multimodal_da/random_bg_atms_amsua_mhs_hrs4_prepbufr_satwnd_ascat.yaml
configs/training/multimodal_da/random_bg_atms_amsua_mhs_prepbufr_satwnd_ascat.yaml
configs/training/obsop/train_obsop.yaml
configs/training/retrieval/esfm_atms_amsua_mhs_hrs4_gdas_tq13.yaml
data_factory/__init__.py
data_factory/_sigma_utils.py
data_factory/calculate_era5_deviation.py
data_factory/npy_prepbufr_qc.py
data_factory/npy_satwnd_qc.py
environment_h100.yml
fusion_result.json
inference/__init__.py
inference/configs/amsua_obsop.json
inference/configs/atms_obsop.json
inference/configs/hrs4_obsop.json
inference/configs/mhs_obsop.json
inference/configs/xichen_forecast.json
inference/era5_forecast_core.py
inference/era5_interp_forecast.py
inference/era5_lr_forecast.py
inference/obsoperator.py
inference/utils/__init__.py
inference/utils/data_utils.py
inference/utils/model_utils.py
main.py
plots/__init__.py
plots/plot_forecast_metrics.py
plots/plot_obsop_metrics.py
requirements_h100.txt
scripts/assimilate/cascade/debug/atms.sh
scripts/assimilate/cascade/train/atms.sh
scripts/assimilate/multimodal/debug/atms_amsua_mhs_prepbufr_satwnd_ascat.sh
scripts/assimilate/multimodal/train/atms_amsua_mhs_prepbufr_satwnd_ascat.sh
scripts/compression/debug/debug_finetune_ar2.sh
scripts/compression/debug/debug_xichenae_lr.sh
scripts/compression/train/train_xichenae_lr_wnorm.sh
scripts/compression/train/train_xichenae_lr_wonorm.sh
scripts/example.sh
scripts/forecast/debug/debug_finetune_ar2.sh
scripts/forecast/debug/debug_pretrain.sh
scripts/forecast/debug/finetune_xichen_state_ar15.sh
scripts/forecast/pretrain_xichen_state_stage2.sh
scripts/forecast/train/finetune_xichen_state_ar10.sh
scripts/forecast/train/finetune_xichen_state_ar12.sh
scripts/forecast/train/finetune_xichen_state_ar15.sh
scripts/forecast/train/finetune_xichen_state_ar15_20260616.sh
scripts/forecast/train/finetune_xichen_state_ar15_20260624.sh
scripts/forecast/train/finetune_xichen_state_ar3.sh
scripts/forecast/train/finetune_xichen_state_ar6.sh
scripts/forecast/train/finetune_xichen_state_ar8.sh
scripts/forecast/train/finetune_xichen_state_obconstarint_ar2.sh
scripts/forecast/train/pretrain_xichen_state.sh
scripts/inference/obsop/eval_amsua.sh
scripts/inference/obsop/eval_atms.sh
scripts/inference/obsop/eval_hrs4.sh
scripts/inference/obsop/eval_mhs.sh
scripts/inference/state_forecast/1p0deg/finetune_xichen_state_ar10.sh
scripts/inference/state_forecast/1p0deg/finetune_xichen_state_ar12.sh
scripts/inference/state_forecast/1p0deg/finetune_xichen_state_ar15.sh
scripts/inference/state_forecast/1p0deg/finetune_xichen_state_ar2.sh
scripts/inference/state_forecast/1p0deg/finetune_xichen_state_ar4.sh
scripts/inference/state_forecast/1p0deg/finetune_xichen_state_ar6.sh
scripts/inference/state_forecast/1p0deg/finetune_xichen_state_ar8.sh
scripts/inference/state_forecast/1p0deg/pretrain_xichen_state.sh
scripts/inference/state_forecast/interp_0p25deg/finetune_ar12.sh
scripts/inference/state_forecast/interp_0p25deg/finetune_ar15.sh
scripts/inference/state_forecast/interp_0p25deg/pretrain_xichen_state.sh
scripts/kill_job.sh
scripts/obsoperator/amsua.sh
scripts/obsoperator/atms.sh
scripts/obsoperator/debug/hrs4_bf16.sh
scripts/obsoperator/debug/hrs4_fp32.sh
scripts/obsoperator/hrs4.sh
scripts/obsoperator/mhs.sh
scripts/retrieval/debug_esfm_xichen_tq13.sh
scripts/retrieval/train_esfm_xichen_tq13.slurm
scripts/retrieval/train_esfm_xichen_tq13_torchrun.slurm
scripts/tmux.sh
setup.py
src/MODULE_INDEX.md
src/__init__.py
src/datamodules/__init__.py
src/datamodules/assimilate/__init__.py
src/datamodules/assimilate/da_cycle/__init__.py
src/datamodules/assimilate/random_bg/__init__.py
src/datamodules/assimilate/random_bg/npydatamodule.py
src/datamodules/assimilate/random_bg/npydataset.py
src/datamodules/compression/state_datamodule.py
src/datamodules/compression/state_dataset.py
src/datamodules/forecast/state_datamodule.py
src/datamodules/forecast/state_dataset.py
src/datamodules/obsoperator/__init__.py
src/datamodules/obsoperator/amsua/__init__.py
src/datamodules/obsoperator/amsua/npydatamodule.py
src/datamodules/obsoperator/amsua/npydataset.py
src/datamodules/obsoperator/atms/__init__.py
src/datamodules/obsoperator/atms/npydatamodule.py
src/datamodules/obsoperator/atms/npydataset.py
src/datamodules/obsoperator/hrs4/__init__.py
src/datamodules/obsoperator/hrs4/npydatamodule.py
src/datamodules/obsoperator/hrs4/npydataset.py
src/datamodules/obsoperator/mhs/__init__.py
src/datamodules/obsoperator/mhs/npydatamodule.py
src/datamodules/obsoperator/mhs/npydataset.py
src/datamodules/retrieval/__init__.py
src/datamodules/retrieval/esfm_retrieval_datamodule.py
src/datamodules/retrieval/esfm_retrieval_dataset.py
src/layers/__init__.py
src/layers/mlp.py
src/layers/patch_embed.py
src/layers/pos_embed.py
src/layers/swin_attn.py
src/layers/uncertainty.py
src/losses/__init__.py
src/losses/crps_gaussian_loss.py
src/losses/retrieval_tq_loss.py
src/metrics/__init__.py
src/metrics/crps.py
src/metrics/retrieval_tq_metrics.py
src/metrics/weighted_acc_rmse.py
src/models/__init__.py
src/models/assimilate/__init__.py
src/models/assimilate/fdvarsolver/__init__.py
src/models/assimilate/fdvarsolver/cascade.py
src/models/assimilate/fdvarsolver/multimodal.py
src/models/assimilate/fdvarsolver/old/amsua.py
src/models/assimilate/fdvarsolver/old/atms.py
src/models/assimilate/fdvarsolver/old/hrs4.py
src/models/assimilate/fdvarsolver/old/mhs.py
src/models/assimilate/fdvarsolver/old/multimodal.py
src/models/assimilate/fdvarsolver/old/prepbufr.py
src/models/assimilate/fdvarsolver/old/satwnd.py
src/models/assimilate/utils/__init__.py
src/models/assimilate/utils/forecast.py
src/models/assimilate/utils/varcost.py
src/models/assimilate/xichenda/__init__.py
src/models/assimilate/xichenda/arch.py
src/models/assimilate/xichenda/arch_fusion.py
src/models/assimilate/xichenda/arch_roe.py
src/models/compression/__init__.py
src/models/compression/arch.py
src/models/compression/arch_.py
src/models/forecast/__init__.py
src/models/forecast/arch.py
src/models/obsoperator/__init__.py
src/models/obsoperator/arch.py
src/models/retrieval/__init__.py
src/models/retrieval/esfm_masked_encoder.py
src/models/retrieval/esfm_retrieval_head.py
src/models/retrieval/esfm_sensor_embedding.py
src/models/retrieval/esfm_swin_unet_backbone.py
src/models/retrieval/esfm_variable_tokenizer.py
src/models/retrieval/esfm_xichen_retrieval.py
src/pipeline/__init__.py
src/pipeline/assimilate/__init__.py
src/pipeline/assimilate/cascade/__init__.py
src/pipeline/assimilate/cascade/random_bg_trainer.py
src/pipeline/assimilate/multimodal/__init__.py
src/pipeline/assimilate/multimodal/random_bg_trainer.py
src/pipeline/base/__init__.py
src/pipeline/base/trainer.py
src/pipeline/compression/__init__.py
src/pipeline/compression/trainer.py
src/pipeline/forecast/__init__.py
src/pipeline/forecast/trainer.py
src/pipeline/obsoperator/__init__.py
src/pipeline/obsoperator/trainer.py
src/pipeline/retrieval/__init__.py
src/pipeline/retrieval/trainer.py
src/utils/__init__.py
src/utils/device.py
src/utils/logger.py
src/utils/lr_scheduler.py
src/utils/model.py
src/utils/parse_config.py
src/utils/tqdm_logger.py
tools/check_retrieval_data.py
tools/evaluate_retrieval_tq13.py
tools/generate_tq13_mean_std.py
tools/infer_retrieval_tq13.py
tools/smoke_retrieval_forward.py
```

## 五、修改后的完整代码
完整代码在 `XiChenPaper_ESFM_retrieval_H100_optimized.zip`；只覆盖修改文件在 `xichen_h100_optimized_overlay.zip`；逐行差异在 `xichen_h100_audit_optimization.patch`。

## 六、Slurm 提交脚本
主脚本：`scripts/retrieval/train_esfm_xichen_tq13.slurm`，按用户模板使用 `srun python main.py`，不需要 torchrun。备选脚本：`scripts/retrieval/train_esfm_xichen_tq13_torchrun.slurm`。

## 七、运行命令
```bash
python -m compileall main.py src tools
python tools/smoke_retrieval_forward.py --device cuda --height 32 --width 64 --batch-size 1
python tools/check_retrieval_data.py --obs_dir /public02/data/Observation/observation_npy/ --era5_dir /public02/data/era5_np181x360_level13 --sensors atms amsua mhs hrs4 gdas_prebufr
sbatch scripts/retrieval/train_esfm_xichen_tq13.slurm
```

## 八、验证和排错指南
- `unknown sensor alias satellite`：说明未应用 nested sensor 修复；确认 `normalize_sensor_list()` 存在并且配置中的 `satellite/conventional` 只作为分组键。
- 找不到 ERA5：确认真实文件为 `YYYY/YYYY-MM-DD/HH:MM:SS-t-1000.npy`，当前版本已支持变量分文件；用 `tools/check_retrieval_data.py` 检查完整性。
- OOM：先设 `model.model_size=tiny datamodule.batch_size=1 training.gradient_accumulation_steps=4 model.tokens_per_sensor=1`。
- NCCL 卡住：检查两进程都启动、`MASTER_PORT` 未冲突、`CUDA_VISIBLE_DEVICES=0,1`、`NCCL_DEBUG=INFO` 日志中 allreduce 正常；如集群网卡命名特殊，覆盖 `NCCL_SOCKET_IFNAME`。
- DataLoader 瓶颈：GPU util 低且 CPU/I/O 高时，调低/调高 `num_workers` 与 `prefetch_factor`，优先确认共享文件系统吞吐。
