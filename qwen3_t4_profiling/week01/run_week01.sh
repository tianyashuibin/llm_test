#!/usr/bin/env bash
# Week0 (plan stage 1) runner: environment manifest + no-profiler baselines.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
out_dir="../results/week01"
mkdir -p "$out_dir"
python_bin="${PYTHON_BIN:-/home/miaohy/.venvs/vllm-cu130/bin/python}"

mode="${1:-all}"
if (( $# )); then shift; fi

model_fp16="Qwen/Qwen3-1.7B"

case "$mode" in
  env)
    "$python_bin" capture_env.py --output "$out_dir/env.json" "$@"
    ;;
  offline)
    # Fixed input/output tokens, forced output length, no profiler.
    # Extra args are passed through, e.g. --batch 1,2,4 --cuda-graphs
    "$python_bin" benchmark_offline.py \
      --model "$model_fp16" \
      --input-tokens 256 \
      --output-tokens 128 \
      --batch 1 \
      --rounds 20 \
      --warmup 3 \
      --output "$out_dir/offline_fp16_b1.json" \
      --csv "$out_dir/offline_fp16_b1.csv" \
      "$@"
    ;;
  online)
    # Requires a separately started vLLM server; see benchmark_online.py header.
    "$python_bin" benchmark_online.py \
      --base-url "${VLLM_BASE_URL:-http://127.0.0.1:9000}" \
      --model "$model_fp16" \
      --input-tokens 256 \
      --output-tokens 128 \
      --concurrency 1 \
      --rounds 20 \
      --output "$out_dir/online_fp16_c1.json" \
      --csv "$out_dir/online_fp16_c1.csv" \
      "$@"
    ;;
  test)
    "$python_bin" -m unittest discover -s tests -v
    ;;
  all)
    "$python_bin" capture_env.py --output "$out_dir/env.json"
    "$python_bin" benchmark_offline.py \
      --model "$model_fp16" \
      --input-tokens 256 \
      --output-tokens 128 \
      --batch 1 \
      --rounds 20 \
      --warmup 3 \
      --output "$out_dir/offline_fp16_b1.json" \
      --csv "$out_dir/offline_fp16_b1.csv"
    ;;
  *)
    cat >&2 <<'EOF'
Usage: bash run_week01.sh {env|offline|online|test|all} [extra args]

  env      capture environment manifest -> ../results/week01/env.json
  offline  repeated no-profiler baseline -> offline_fp16_b1.{json,csv}
  online   streaming TTFT/TPOT baseline against a running vLLM server
  test     run local unit tests (no GPU needed)
  all      env + offline
EOF
    exit 2
    ;;
esac
