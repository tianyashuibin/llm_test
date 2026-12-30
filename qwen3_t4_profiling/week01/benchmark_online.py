"""Streaming-client baseline against a running vLLM OpenAI-compatible server.

Measures TTFT, request latency, TPOT and (for concurrency > 1) window
throughput. Uses only the standard library plus transformers (for building the
fixed-token prompt).

Start the server separately, e.g.:
    vllm serve Qwen/Qwen3-1.7B --dtype half --max-model-len 1024 --port 9000 \
        --gpu-memory-utilization 0.7 --enforce-eager \
        --no-enable-prefix-caching --no-enable-chunked-prefill

Then:
    python benchmark_online.py --base-url http://127.0.0.1:9000 \
        --model Qwen/Qwen3-1.7B --input-tokens 256 --output-tokens 128 \
        --concurrency 1 --rounds 20 \
        --output ../results/week01/online_fp16_c1.json \
        --csv ../results/week01/online_fp16_c1.csv

Notes (see MEASUREMENT_SPEC.md):
- TTFT is client-observed time to the first non-empty streamed chunk.
- TPOT = (end - first_token_time) / (output_tokens - 1); the first token is
  excluded because it is covered by TTFT.
- Text chunks are not guaranteed to be one token each. Server-reported
  usage.completion_tokens (stream_options.include_usage) is preferred; if the
  server does not return usage, chunk count is used and flagged as approximate.
"""

import argparse
import csv
import datetime
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from common import build_prompt_ids, summarize


def stream_request(base_url, model, prompt_ids, max_tokens, timeout=600.0):
    """Send one streaming completion request and return raw timing fields."""
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt_ids,
            "max_tokens": max_tokens,
            "temperature": 0,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    first_token_time = None
    chunks_with_text = 0
    usage = None
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw in response:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            now = time.perf_counter()
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices and choices[0].get("text"):
                if first_token_time is None:
                    first_token_time = now
                chunks_with_text += 1
    end = time.perf_counter()

    if usage and usage.get("completion_tokens"):
        output_tokens = int(usage["completion_tokens"])
        output_tokens_source = "usage"
    else:
        output_tokens = chunks_with_text
        output_tokens_source = "chunk_count_approx"

    ttft = None if first_token_time is None else first_token_time - start
    if ttft is not None and output_tokens > 1:
        tpot = (end - first_token_time) / (output_tokens - 1)
    else:
        tpot = None
    return {
        "start_time": start,
        "end_time": end,
        "ttft_seconds": ttft,
        "latency_seconds": end - start,
        "output_tokens": output_tokens,
        "output_tokens_source": output_tokens_source,
        "tpot_seconds": tpot,
        "decode_tokens_per_second": (
            (output_tokens - 1) / (end - first_token_time)
            if ttft is not None and output_tokens > 1
            else None
        ),
    }


def run_worker(worker_id, base_url, model, prompt_ids, args, barrier, results):
    barrier.wait()
    for round_index in range(args.rounds):
        try:
            record = stream_request(
                base_url, model, prompt_ids, args.output_tokens, args.timeout
            )
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            results.append(
                {
                    "worker": worker_id,
                    "round": round_index,
                    "error": repr(exc),
                }
            )
            continue
        record.update({"worker": worker_id, "round": round_index})
        results.append(record)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:9000")
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="tokenizer path/repo (default: same as --model)",
    )
    parser.add_argument("--input-tokens", type=int, default=256)
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--output", type=Path, default=Path("results/week01/online.json")
    )
    parser.add_argument("--csv", type=Path, default=None)
    args = parser.parse_args(argv)
    if min(
        args.input_tokens,
        args.output_tokens,
        args.concurrency,
        args.rounds,
    ) < 1:
        parser.error("token counts, concurrency and rounds must be positive")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    prompt_ids = build_prompt_ids(tokenizer, args.input_tokens)

    barrier = threading.Barrier(args.concurrency)
    results = []
    threads = [
        threading.Thread(
            target=run_worker,
            args=(
                worker_id,
                args.base_url,
                args.model,
                prompt_ids,
                args,
                barrier,
                results,
            ),
        )
        for worker_id in range(args.concurrency)
    ]
    for thread in threads:
        thread.start()
    window_start = time.perf_counter()
    barrier.wait()
    for thread in threads:
        thread.join()
    window_end = time.perf_counter()

    errors = [r for r in results if "error" in r]
    ok = sorted(
        (r for r in results if "error" not in r),
        key=lambda r: (r["worker"], r["round"]),
    )
    window_seconds = window_end - window_start
    total_output_tokens = sum(r["output_tokens"] for r in ok)
    summary = {}
    for key in ("ttft_seconds", "latency_seconds", "tpot_seconds", "decode_tokens_per_second"):
        values = [r[key] for r in ok if r[key] is not None]
        if values:
            summary[key] = summarize(values)
    summary["window_seconds"] = window_seconds
    summary["total_output_tokens"] = total_output_tokens
    summary["output_tokens_per_second_window"] = (
        total_output_tokens / window_seconds if window_seconds > 0 else None
    )
    summary["completed_requests"] = len(ok)
    summary["error_requests"] = len(errors)

    metadata = {
        "schema": "week01.online.v1",
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "base_url": args.base_url,
        "model": args.model,
        "input_tokens": args.input_tokens,
        "output_tokens_requested": args.output_tokens,
        "concurrency": args.concurrency,
        "rounds_per_worker": args.rounds,
        "profiler": False,
        "measurement": "streaming client (TTFT, latency, TPOT)",
        "note": (
            "Text chunks may not equal tokens; output token counts prefer "
            "server usage.completion_tokens, else approximate chunk count."
        ),
    }
    report = {"metadata": metadata, "summary": summary, "requests": ok, "errors": errors}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "worker",
            "round",
            "ttft_seconds",
            "latency_seconds",
            "output_tokens",
            "output_tokens_source",
            "tpot_seconds",
            "decode_tokens_per_second",
        ]
        with args.csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(ok)
    print(json.dumps({"metadata": metadata, "summary": summary}, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
