"""Offline repeated baseline for vLLM with NO profiler attached.

This is the performance-measurement half of week01: unlike
profile_single_request.py it never calls torch.cuda.profiler / nvtx, so the
timings are real request latencies rather than profiler-distorted numbers.

Each configuration runs `warmup` unmeasured requests, then `rounds` measured
requests. Every round is kept in the JSON/CSV output, and per-config summaries
report median / P95 / min / max / mean / stdev.

Usage:
    python benchmark_offline.py --model Qwen/Qwen3-1.7B --batch 1 \
        --input-tokens 256 --output-tokens 128 --rounds 20 \
        --output ../results/week01/offline_fp16_b1.json \
        --csv ../results/week01/offline_fp16_b1.csv
"""

import argparse
import csv
import datetime
import json
import os
import subprocess
import time
from pathlib import Path

from common import build_prompt_ids, summarize


def sample_gpu():
    """Best-effort single nvidia-smi sample; returns {} when unavailable."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,power.draw,clocks.sm,"
                "clocks.mem,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except Exception:
        return {}
    line = out.strip().splitlines()[0] if out.strip() else ""
    parts = [p.strip() for p in line.split(",")]
    if len(parts) != 5:
        return {}
    keys = [
        "temperature_c",
        "power_w",
        "sm_clock_mhz",
        "mem_clock_mhz",
        "gpu_utilization_pct",
    ]
    result = {}
    for key, value in zip(keys, parts):
        try:
            result[key] = float(value)
        except ValueError:
            result[key] = None
    return result


def parse_batches(text):
    try:
        batches = [int(x) for x in text.split(",") if x.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid --batch: {text!r}") from exc
    if not batches or any(b < 1 for b in batches):
        raise argparse.ArgumentTypeError("--batch values must be positive integers")
    return batches


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--input-tokens", type=int, default=256)
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument(
        "--batch",
        type=parse_batches,
        default=[1],
        help="comma-separated batch sizes, e.g. 1 or 1,2,4",
    )
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--max-model-len", type=int, default=1024)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.7)
    parser.add_argument("--cuda-graphs", action="store_true")
    parser.add_argument(
        "--pause",
        type=float,
        default=0.0,
        help="seconds to sleep between measured rounds (GPU cool-down)",
    )
    parser.add_argument(
        "--no-gpu-sampling",
        action="store_true",
        help="skip the per-round nvidia-smi sample",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/week01/offline.json")
    )
    parser.add_argument(
        "--csv", type=Path, default=None, help="optional per-round CSV path"
    )
    args = parser.parse_args(argv)
    if min(args.input_tokens, args.output_tokens, args.rounds, args.warmup) < 1:
        parser.error("token counts, rounds and warmup must be positive")
    if args.input_tokens + args.output_tokens > args.max_model_len:
        parser.error("input + output exceeds max-model-len")
    if args.pause < 0:
        parser.error("--pause must be non-negative")
    return args


def main(argv=None):
    args = parse_args(argv)

    # Keep the GPU executor in this process (same as profile_single_request.py).
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=args.model,
        dtype="half",
        tensor_parallel_size=1,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=not args.cuda_graphs,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
    )
    tokenizer = llm.get_tokenizer()
    prompt_ids = build_prompt_ids(tokenizer, args.input_tokens)
    params = SamplingParams(
        temperature=0, max_tokens=args.output_tokens, ignore_eos=True
    )
    prompt = {"prompt_token_ids": prompt_ids}

    metadata = {
        "schema": "week01.offline.v1",
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model": args.model,
        "gpu": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "vllm_version": vllm.__version__,
        "cuda_version": torch.version.cuda,
        "input_tokens": args.input_tokens,
        "output_tokens": args.output_tokens,
        "warmup_requests_per_config": args.warmup,
        "rounds_per_config": args.rounds,
        "enforce_eager": not args.cuda_graphs,
        "prefix_caching": False,
        "chunked_prefill": False,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "profiler": False,
        "note": (
            "No Nsight/profiler attached; these are real request latencies. "
            "Forced output length and padded input are for performance only, "
            "not a quality evaluation."
        ),
    }

    experiments = []
    csv_rows = []
    for batch in args.batch:
        prompts = [prompt] * batch
        for _ in range(args.warmup):
            llm.generate(prompts, params, use_tqdm=False)
        torch.cuda.synchronize()

        rounds = []
        for round_index in range(args.rounds):
            if args.pause > 0 and round_index > 0:
                time.sleep(args.pause)
            gpu_before = {} if args.no_gpu_sampling else sample_gpu()
            start = time.perf_counter()
            outputs = llm.generate(prompts, params, use_tqdm=False)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            gpu_after = {} if args.no_gpu_sampling else sample_gpu()

            got = [len(o.outputs[0].token_ids) for o in outputs]
            if any(g != args.output_tokens for g in got):
                raise RuntimeError(
                    f"output length not forced: got {got}, "
                    f"expected {args.output_tokens}"
                )
            total_output_tokens = sum(got)
            record = {
                "batch": batch,
                "round": round_index,
                "elapsed_seconds": elapsed,
                "latency_seconds_per_request": elapsed,
                "total_output_tokens": total_output_tokens,
                "output_tokens_per_second_including_prefill": (
                    total_output_tokens / elapsed
                ),
                "output_tokens_per_second_per_request": (
                    args.output_tokens / elapsed
                ),
                "gpu_before": gpu_before,
                "gpu_after": gpu_after,
            }
            rounds.append(record)
            csv_rows.append(
                {
                    "experiment": f"batch{batch}",
                    "batch": batch,
                    "round": round_index,
                    "elapsed_seconds": f"{elapsed:.6f}",
                    "latency_seconds_per_request": f"{elapsed:.6f}",
                    "total_output_tokens": total_output_tokens,
                    "output_tokens_per_second_including_prefill": (
                        f"{record['output_tokens_per_second_including_prefill']:.4f}"
                    ),
                    "temperature_c": gpu_after.get("temperature_c", ""),
                    "power_w": gpu_after.get("power_w", ""),
                    "sm_clock_mhz": gpu_after.get("sm_clock_mhz", ""),
                    "mem_clock_mhz": gpu_after.get("mem_clock_mhz", ""),
                }
            )

        summary = {
            key: summarize([r[key] for r in rounds])
            for key in (
                "elapsed_seconds",
                "latency_seconds_per_request",
                "output_tokens_per_second_including_prefill",
                "output_tokens_per_second_per_request",
            )
        }
        experiments.append(
            {"batch": batch, "summary": summary, "rounds": rounds}
        )

    report = {"metadata": metadata, "experiments": experiments}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    for exp in experiments:
        print(
            f"batch={exp['batch']} "
            f"median_latency={exp['summary']['latency_seconds_per_request']['median']:.4f}s "
            f"p95={exp['summary']['latency_seconds_per_request']['p95']:.4f}s "
            f"median_tps={exp['summary']['output_tokens_per_second_including_prefill']['median']:.2f}"
        )


if __name__ == "__main__":
    main()
