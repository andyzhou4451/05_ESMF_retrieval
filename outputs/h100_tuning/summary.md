# H100 single-GPU tuning summary

- dry_run: True
- torch_version: 2.10.0+cpu
- cuda_version: None
- gpu_name: unavailable in this runtime

## Candidate results

- bs=2 patch=4 precision=bf16 workers=8 prefetch=4 compile=True sps=3.682 mem=0.000 oom=False nan=False err=
- bs=16 patch=8 precision=fp16 workers=12 prefetch=4 compile=True sps=24.973 mem=0.000 oom=False nan=False err=

## Recommended configuration

- batch_size: 16
- patch_size: 8
- num_workers: 12
- prefetch_factor: 4
- pin_memory: True
- persistent_workers: True
- precision: fp16
- channels_last: True
- compile: True
- oom: False
- nan_or_inf: False
- error: 
- compile_error: 
- max_memory_allocated_gb: 0.0
- max_memory_reserved_gb: 0.0
- memory_utilization: 0.0
- free_memory_gb: 0.0
- total_memory_gb: 0.0
- effective_batch_size: 16
- step_time_mean: 0.6406935260000637
- step_time_p50: 0.6406935260000637
- step_time_p90: 0.6406935260000637
- samples_per_second: 24.972938465431614
- tokens_or_pixels_per_second: 41554.969606478204
- data_time_sec: 0.0028738500000144995
- forward_time_sec: 0.1379976829999805
- backward_time_sec: 0.498563908000051
- optimizer_time_sec: 0.0011071010000023307
- gpu_utilization: None
- gpu_name: cpu
- cuda_version: None
- torch_version: 2.10.0+cpu
- trial_index: 1

选择原则：先排除 OOM/NaN/Inf，再约束 reserved 显存不超过 max_memory_utilization 且保留 min_free_memory_gb，最后在接近最高吞吐的候选中选择更稳、更小显存压力的配置。
