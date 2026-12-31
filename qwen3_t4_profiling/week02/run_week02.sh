#!/usr/bin/env bash
# Week02 (plan stage 2) runner: module->kernel mapping, timeline, NCU DRAM bytes,
# and the bandwidth lower-bound model.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
out_dir="../results/week02"
mkdir -p "$out_dir"
python_bin="${PYTHON_BIN:-/home/miaohy/.venvs/vllm-cu130/bin/python}"

mode="${1:-all}"
if (( $# )); then shift; fi

case "$mode" in
  test)
    "$python_bin" -m unittest discover -s tests -v
    ;;
  modules)
    # NVTX module context + CUDA profiler range for nsys.
    nsys profile --trace=cuda,nvtx --sample=none \
      --capture-range=cudaProfilerApi --capture-range-end=stop \
      --force-overwrite=true \
      --output "${out_dir}/modules_fp16" \
      "$python_bin" profile_modules.py \
      --output "${out_dir}/modules_fp16.json" "$@"
    ;;
  timeline)
    "$python_bin" nsys_timeline.py \
      --nsys-rep "${out_dir}/modules_fp16.nsys-rep" \
      --out-prefix "${out_dir}/timeline_fp16" "$@"
    ;;
  ncu)
    bash ncu_lm_head.sh "$@"
    ;;
  model)
    "$python_bin" bandwidth_model.py \
      --context-len 256 \
      --measured-json ../results/week01/online_fp16_c1.json \
      --timeline-json "${out_dir}/timeline_fp16.json" \
      --output "${out_dir}/bandwidth_model.json" "$@"
    ;;
  all)
    nsys profile --trace=cuda,nvtx --sample=none \
      --capture-range=cudaProfilerApi --capture-range-end=stop \
      --force-overwrite=true \
      --output "${out_dir}/modules_fp16" \
      "$python_bin" profile_modules.py \
      --output "${out_dir}/modules_fp16.json"
    "$python_bin" nsys_timeline.py \
      --nsys-rep "${out_dir}/modules_fp16.nsys-rep" \
      --out-prefix "${out_dir}/timeline_fp16"
    "$python_bin" bandwidth_model.py \
      --context-len 256 \
      --measured-json ../results/week01/online_fp16_c1.json \
      --output "${out_dir}/bandwidth_model.json"
    ;;
  *)
    cat >&2 <<'EOF'
Usage: bash run_week02.sh {test|modules|timeline|ncu|model|all} [extra args]

  test      local unit tests (no GPU needed)
  modules   nsys capture with per-module NVTX ranges -> results/week02/modules_fp16.*
  timeline  export sqlite + summarize kernel timeline / module map
  ncu       targeted NCU DRAM-byte capture of lm_head GEMV (LAUNCH_SKIP, METRICS)
  model     bandwidth lower bound vs week01 measured TPOT
  all       modules + timeline + model
EOF
    exit 2
    ;;
esac
