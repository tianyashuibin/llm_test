#!/usr/bin/env bash
# Targeted NCU capture of the lm_head GEMV to collect DRAM bytes, duration,
# L2 hit rate and device clock.
#
# Kernel names alone cannot isolate lm_head: the same gemvx template instance
# is shared by lm_head, qkv_proj, o_proj and gate_up_proj, and down_proj only
# differs in a template int. So filter by the "lm_head" NVTX range pushed by
# profile_modules.py, and keep the gemvx regex as a secondary guard.
#
# Launch instances are counted among the filtered (lm_head) launches:
#   LAUNCH_SKIP=0  -> the first lm_head GEMV (prefill step's sampling logits,
#                     still M=1, same shape as decode)
#   LAUNCH_SKIP=1  -> the first decode-step lm_head GEMV
# Metric availability depends on the T4 / NCU version. If a metric is rejected,
# run `ncu --query-metrics | grep <name>` and override METRICS.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
out_dir="../results/week02"
mkdir -p "$out_dir"
python_bin="${PYTHON_BIN:-/home/miaohy/.venvs/vllm-cu130/bin/python}"

nvtx_include="${NVTX_INCLUDE:-lm_head/}"
kernel_regex="${KERNEL_REGEX:-gemvx::kernel.*__half}"
launch_skip="${LAUNCH_SKIP:-1}"
launch_count="${LAUNCH_COUNT:-1}"
metrics="${METRICS:-gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__cycles_elapsed.avg.per_second}"
export_name="${EXPORT_NAME:-ncu_lm_head}"

ncu --profile-from-start off --target-processes all \
  --nvtx --nvtx-include "${nvtx_include}" \
  --kernel-name-base demangled --kernel-name "regex:${kernel_regex}" \
  --launch-skip "$launch_skip" --launch-count "$launch_count" \
  --metrics "$metrics" --force-overwrite \
  --export "${out_dir}/${export_name}" \
  "$python_bin" profile_modules.py \
  --input-tokens "${INPUT_TOKENS:-256}" \
  --output-tokens "${OUTPUT_TOKENS:-128}" \
  --output "${out_dir}/ncu_${export_name}.json" \
  "$@"
