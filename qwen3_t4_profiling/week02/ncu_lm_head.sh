#!/usr/bin/env bash
# Targeted NCU capture of the lm_head GEMV (and any kernel matching KERNEL_REGEX)
# to collect DRAM bytes, duration, L2 hit rate and device clock.
#
# Metric availability depends on the T4 / NCU version. If a metric is rejected,
# run `ncu --query-metrics | grep <name>` and override METRICS.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
out_dir="../results/week02"
mkdir -p "$out_dir"
python_bin="${PYTHON_BIN:-/home/miaohy/.venvs/vllm-cu130/bin/python}"

kernel_regex="${KERNEL_REGEX:-gemvx::kernel.*__half}"
launch_skip="${LAUNCH_SKIP:-0}"
launch_count="${LAUNCH_COUNT:-1}"
metrics="${METRICS:-gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__cycles_elapsed.avg.per_second}"
export_name="${EXPORT_NAME:-ncu_lm_head}"

# Uses the week01 profile_single_request.py so the workload (input 256,
# output 32 by default) matches the earlier capture. Override INPUT_TOKENS /
# OUTPUT_TOKENS to match week01's 256/128 if desired.
"$python_bin" - <<'PY' >/dev/null 2>&1 || true
PY

ncu --profile-from-start off --target-processes all \
  --kernel-name-base demangled --kernel-name "regex:${kernel_regex}" \
  --launch-skip "$launch_skip" --launch-count "$launch_count" \
  --metrics "$metrics" --force-overwrite \
  --export "${out_dir}/${export_name}" \
  "$python_bin" ../profile_single_request.py \
  --input-tokens "${INPUT_TOKENS:-256}" \
  --output-tokens "${OUTPUT_TOKENS:-128}" \
  --output "${out_dir}/ncu_${export_name}.json" \
  "$@"
