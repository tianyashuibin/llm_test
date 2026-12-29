"""Shared helpers for the week01 baseline scripts (stdlib only).

Keeping this module free of torch/vllm imports lets the statistics and
prompt-building code be unit-tested on a machine without a GPU.
"""

import statistics

# Same marker/question/filler as profile_single_request.py so week01 prompts are
# token-for-token comparable with the earlier profiling runs.
MARKER = "__QWEN_PROFILE_USER_CONTENT_7b49__"
QUESTION = "请解释大语言模型推理中 prefill 和 decode 的区别。"
FILLER = " 推理"


def percentile(values, p):
    """Linear-interpolated percentile (same definition as numpy.percentile)."""
    if not values:
        raise ValueError("values must not be empty")
    if not 0 <= p <= 100:
        raise ValueError("p must be in [0, 100]")
    ordered = sorted(values)
    k = (len(ordered) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo))


def summarize(values):
    """Summary statistics required by week01: median, P95, min/max (+mean/stdev)."""
    if not values:
        raise ValueError("values must not be empty")
    return {
        "n": len(values),
        "median": statistics.median(values),
        "mean": statistics.mean(values),
        "p95": percentile(values, 95),
        "min": min(values),
        "max": max(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def build_prompt_ids(tokenizer, input_tokens):
    """Build a chat-templated prompt of exactly ``input_tokens`` tokens.

    The filler text is a controlled workload for performance experiments only;
    it is not a quality evaluation (see MEASUREMENT_SPEC.md).
    """
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": MARKER}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if not isinstance(rendered, str) or rendered.count(MARKER) != 1:
        raise ValueError("chat template must render user content exactly once")
    before, after = rendered.split(MARKER)
    prefix = tokenizer.encode(before, add_special_tokens=False)
    suffix = tokenizer.encode(after, add_special_tokens=False)
    content = tokenizer.encode(QUESTION, add_special_tokens=False)
    needed = input_tokens - len(prefix) - len(content) - len(suffix)
    if needed < 0:
        raise ValueError(
            "input-tokens is too small for the chat template and question"
        )
    filler = tokenizer.encode(FILLER, add_special_tokens=False)
    if not filler:
        raise ValueError("filler text must encode to at least one token")
    padding = (filler * ((needed + len(filler) - 1) // len(filler)))[:needed]
    prompt_ids = prefix + content + padding + suffix
    if len(prompt_ids) != input_tokens:
        raise AssertionError(
            f"prompt length {len(prompt_ids)} != requested {input_tokens}"
        )
    return prompt_ids
