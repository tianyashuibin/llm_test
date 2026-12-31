"""Roofline lower bound for single-request decode of Qwen3 on T4.

t >= max(FLOPs / sustained compute throughput, DRAM bytes / sustained bandwidth)

Counts the minimum necessary bytes for batch=1 decode (all linear/lm_head
weights read once, KV cache read once) and compares the lower bound with a
measured no-profiler TPOT from week01. Also reports the effective bandwidth
implied by the measurement, separately from the theoretical minimum bytes.

Usage:
    python bandwidth_model.py --measured-tpot 0.02562
    python bandwidth_model.py --config /path/to/config.json \
        --measured-tpot 0.02562 --output ../results/week02/bandwidth_model.json
"""

import argparse
import json
from pathlib import Path

# Qwen3-1.7B defaults (from the captured config.json).
DEFAULTS = {
    "hidden_size": 2048,
    "num_hidden_layers": 28,
    "vocab_size": 151936,
    "intermediate_size": 6144,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "tie_word_embeddings": True,
}

# Tesla T4 specs: 320 GB/s DRAM peak, 65 TFLOPS FP16 tensor core (with FP32 accumulate).
T4_PEAK_BW_GBS = 320.0
T4_PEAK_FP16_TFLOPS = 65.0


def load_config(path):
    config = dict(DEFAULTS)
    if path is None:
        return config
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in DEFAULTS:
        if key in data:
            config[key] = data[key]
    if "head_dim" not in data and "hidden_size" in data and "num_attention_heads" in data:
        config["head_dim"] = data["hidden_size"] // data["num_attention_heads"]
    return config


def model_counts(config, context_len, bytes_per_param=2):
    """Return parameter counts, FLOPs and minimum DRAM bytes for one decode token."""
    h = config["hidden_size"]
    layers = config["num_hidden_layers"]
    vocab = config["vocab_size"]
    inter = config["intermediate_size"]
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    head_dim = config["head_dim"]

    q_params = h * (heads * head_dim)
    kv_params = h * (kv_heads * head_dim)  # k_proj
    k_params = kv_params
    v_params = kv_params
    o_params = (heads * head_dim) * h
    gate_params = h * inter
    up_params = h * inter
    down_params = inter * h
    per_layer = q_params + k_params + v_params + o_params + gate_params + up_params + down_params
    linear_params = per_layer * layers
    lm_head_params = vocab * h

    # Tied embeddings: embed_tokens shares lm_head's weight, but logits still
    # require reading the full matrix each decode step. Embedding lookup reads
    # one row per token (negligible, included as h * bytes_per_param).
    weight_params_read = linear_params + lm_head_params
    weight_bytes = weight_params_read * bytes_per_param
    embed_lookup_bytes = h * bytes_per_param

    # KV cache read: K and V for all layers at the current context length.
    kv_bytes = (
        2 * layers * kv_heads * head_dim * context_len * bytes_per_param
    )

    # FLOPs: 2 * params for each linear/lm_head matvec; attention QK^T and AV.
    flops_linear = 2 * weight_params_read
    flops_attn = 4 * layers * context_len * heads * head_dim
    flops = flops_linear + flops_attn

    return {
        "per_layer_params": per_layer,
        "linear_params": linear_params,
        "lm_head_params": lm_head_params,
        "lm_head_bytes": lm_head_params * bytes_per_param,
        "weight_params_read": weight_params_read,
        "weight_bytes": weight_bytes,
        "embed_lookup_bytes": embed_lookup_bytes,
        "kv_cache_bytes": kv_bytes,
        "total_dram_bytes": weight_bytes + embed_lookup_bytes + kv_bytes,
        "flops_linear": flops_linear,
        "flops_attention": flops_attn,
        "flops": flops,
    }


def estimate(config, context_len, peak_bw_gbs, peak_tflops, bytes_per_param=2):
    counts = model_counts(config, context_len, bytes_per_param)
    t_mem = counts["total_dram_bytes"] / (peak_bw_gbs * 1e9)
    t_compute = counts["flops"] / (peak_tflops * 1e12)
    counts.update(
        {
            "context_len": context_len,
            "peak_bw_gbs": peak_bw_gbs,
            "peak_fp16_tflops": peak_tflops,
            "t_memory_lower_bound_s": t_mem,
            "t_compute_lower_bound_s": t_compute,
            "t_lower_bound_s": max(t_mem, t_compute),
            "lm_head_memory_lower_bound_s": counts["lm_head_bytes"]
            / (peak_bw_gbs * 1e9),
            "bound": "memory" if t_mem >= t_compute else "compute",
        }
    )
    return counts


def compare_with_measurement(counts, measured_tpot_s):
    counts["measured_tpot_s"] = measured_tpot_s
    if measured_tpot_s and measured_tpot_s > 0:
        counts["effective_bw_gbs"] = counts["total_dram_bytes"] / measured_tpot_s / 1e9
        counts["effective_bw_pct_of_peak"] = (
            counts["effective_bw_gbs"] / counts["peak_bw_gbs"] * 100.0
        )
        counts["tpot_over_lower_bound"] = measured_tpot_s / counts["t_lower_bound_s"]
    return counts


def compare_lm_head_timing(counts, timeline_summary, output_tokens):
    """Attach measured lm_head GEMV time from the nsys timeline summary.

    timeline_summary is the JSON written by nsys_timeline.py; its lm_head row
    totals kernel time over one measured request of output_tokens tokens.
    """
    if not output_tokens or output_tokens <= 0:
        return counts
    rows = timeline_summary.get("by_nvtx_range", [])
    row = next((r for r in rows if r.get("nvtx_range") == "lm_head"), None)
    if row is None:
        return counts

    total_s = row["total_ms"] / 1000.0
    per_token_s = total_s / output_tokens
    lower_bound_s = counts["lm_head_memory_lower_bound_s"]
    counts["lm_head_measured_calls"] = row.get("count")
    counts["lm_head_measured_total_s"] = total_s
    counts["lm_head_measured_per_token_s"] = per_token_s
    counts["lm_head_over_lower_bound"] = per_token_s / lower_bound_s
    counts["lm_head_effective_bw_gbs"] = counts["lm_head_bytes"] / per_token_s / 1e9
    counts["lm_head_effective_bw_pct_of_peak"] = (
        counts["lm_head_effective_bw_gbs"] / counts["peak_bw_gbs"] * 100.0
    )
    if "measured_tpot_s" in counts:
        counts["lm_head_pct_of_measured_tpot"] = (
            per_token_s / counts["measured_tpot_s"] * 100.0
        )
        counts["measured_non_lm_head_tpot_s"] = (
            counts["measured_tpot_s"] - per_token_s
        )
    return counts


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--context-len", type=int, default=256)
    parser.add_argument("--peak-bw-gbs", type=float, default=T4_PEAK_BW_GBS)
    parser.add_argument("--peak-tflops", type=float, default=T4_PEAK_FP16_TFLOPS)
    parser.add_argument(
        "--measured-tpot",
        type=float,
        default=None,
        help="measured TPOT in seconds (from week01 online baseline)",
    )
    parser.add_argument(
        "--measured-json",
        type=Path,
        default=None,
        help="week01 online JSON; reads summary.tpot_seconds.median",
    )
    parser.add_argument(
        "--timeline-json",
        type=Path,
        default=None,
        help="nsys_timeline.py summary JSON; adds measured lm_head GEMV time",
    )
    parser.add_argument(
        "--output-tokens",
        type=int,
        default=128,
        help="output tokens in the profiled request (for per-token lm_head time)",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("../results/week02/bandwidth_model.json")
    )
    args = parser.parse_args(argv)
    if args.context_len < 0:
        parser.error("--context-len must be non-negative")
    if args.peak_bw_gbs <= 0 or args.peak_tflops <= 0:
        parser.error("throughput limits must be positive")
    if args.measured_tpot is not None and args.measured_tpot <= 0:
        parser.error("--measured-tpot must be positive")
    if args.output_tokens <= 0:
        parser.error("--output-tokens must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    measured = args.measured_tpot
    if measured is None and args.measured_json is not None:
        data = json.loads(args.measured_json.read_text(encoding="utf-8"))
        measured = data["summary"]["tpot_seconds"]["median"]
    config = load_config(args.config)
    counts = estimate(
        config, args.context_len, args.peak_bw_gbs, args.peak_tflops
    )
    if measured is not None:
        counts = compare_with_measurement(counts, measured)
    if args.timeline_json is not None:
        timeline = json.loads(args.timeline_json.read_text(encoding="utf-8"))
        counts = compare_lm_head_timing(counts, timeline, args.output_tokens)
    report = {"schema": "week02.bandwidth_model.v1", "config": config, "estimate": counts}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
