"""Offline vLLM single request with NVTX ranges around model modules.

Run under nsys with CUDA profiler capture, e.g.:

    nsys profile --trace=cuda,nvtx --sample=none \
        --capture-range=cudaProfilerApi --capture-range-end=stop \
        --force-overwrite=true --output=../results/week02/modules_fp16 \
        /home/miaohy/.venvs/vllm-cu130/bin/python profile_modules.py \
        --output ../results/week02/modules_fp16.json

The NVTX labels aggregate across layers (e.g. "self_attn.q_proj",
"mlp.gate_proj", "lm_head") so nsys_timeline.py can sum kernel time per
module category. Hooks only work in eager mode; with --cuda-graphs the
replayed graph does not call Python hooks per module.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Reuse week01's exact prompt builder so inputs match the baseline.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "week01"))
from common import build_prompt_ids  # noqa: E402


def module_label(name):
    """Map a vLLM/Qwen3 module path to an aggregated NVTX label."""
    if name == "lm_head":
        return "lm_head"
    if name == "model.embed_tokens":
        return "embed_tokens"
    parts = name.split(".")
    if len(parts) >= 2 and parts[0] == "model" and parts[1] == "layers":
        # model.layers.<i>.<rest...>
        rest = parts[3:]
        if rest:
            return ".".join(rest)
    return name


def profiled_module_types():
    """Return module classes to instrument.

    vLLM replaces nn.Linear / nn.Embedding with its own parallel layers
    (LinearBase subclasses, VocabParallelEmbedding), so plain isinstance
    checks against nn.Linear find nothing. Include both families.
    """
    from torch import nn

    types = [nn.Linear, nn.Embedding]
    try:
        from vllm.model_executor.layers.linear import LinearBase
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            VocabParallelEmbedding,
        )
    except ImportError:
        pass
    else:
        types.extend([LinearBase, VocabParallelEmbedding])
    return tuple(types)


class _MethodPatch:
    """Monkey-patch a bound entry point (e.g. lm_head.compute_logits).

    vLLM V1 calls lm_head.compute_logits() directly, which bypasses
    nn.Module.__call__, so forward hooks never fire for the lm_head GEMV.
    remove() restores the original lookup.
    """

    def __init__(self, module, name):
        self._module = module
        self._name = name
        self._had_instance_attr = name in module.__dict__
        self._original = getattr(module, name)

    def remove(self):
        if self._had_instance_attr:
            setattr(self._module, self._name, self._original)
        else:
            self._module.__dict__.pop(self._name, None)


def _patch_lm_head(model, torch, label="lm_head"):
    """Wrap the lm_head logits GEMV entry point in an NVTX range.

    The logits path bypasses nn.Module.__call__ (no forward hooks), and in
    some vLLM versions it also bypasses compute_logits by calling
    quant_method.apply directly. Patch quant_method.apply when available so
    the range covers the GEMV regardless of which wrapper invokes it; fall
    back to compute_logits / forward otherwise.

    Returns (patch_handle, count) or (None, 0) if lm_head is not found.
    """
    try:
        lm_head = model.get_submodule("lm_head")
    except AttributeError:
        return None, 0

    target = lm_head
    method = "compute_logits" if hasattr(lm_head, "compute_logits") else "forward"
    quant_method = getattr(lm_head, "quant_method", None)
    if quant_method is not None and hasattr(quant_method, "apply"):
        target, method = quant_method, "apply"
    original = getattr(target, method)

    def wrapped(*args, **kwargs):
        torch.cuda.nvtx.range_push(label)
        try:
            return original(*args, **kwargs)
        finally:
            torch.cuda.nvtx.range_pop()

    patch = _MethodPatch(target, method)
    setattr(target, method, wrapped)
    return patch, 1


def instrument_modules(llm):
    """Attach NVTX push/pop hooks to linear/embedding modules."""
    import torch

    module_types = profiled_module_types()
    labels = {}
    hooks = []
    model = llm.llm_engine.model_executor.driver_worker.model_runner.model
    for name, module in model.named_modules():
        if name == "lm_head":
            # Handled below via a compute_logits patch, not forward hooks.
            continue
        if not isinstance(module, module_types):
            continue
        label = module_label(name)

        def pre_hook(_module, _inputs, _label=label):
            torch.cuda.nvtx.range_push(_label)

        def post_hook(_module, _inputs, _output, _label=label):
            torch.cuda.nvtx.range_pop()

        hooks.append(module.register_forward_pre_hook(pre_hook))
        hooks.append(module.register_forward_hook(post_hook))
        labels[label] = labels.get(label, 0) + 1

    lm_patch, lm_count = _patch_lm_head(model, torch)
    if lm_patch is not None:
        hooks.append(lm_patch)
        labels["lm_head"] = labels.get("lm_head", 0) + lm_count
    return labels, hooks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--input-tokens", type=int, default=256)
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--max-model-len", type=int, default=1024)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.7)
    parser.add_argument("--cuda-graphs", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("../results/week02/modules_fp16.json"))
    args = parser.parse_args()
    if min(args.input_tokens, args.output_tokens, args.warmup) < 1:
        parser.error("token counts and warmup must be positive")
    if args.input_tokens + args.output_tokens > args.max_model_len:
        parser.error("input + output exceeds max-model-len")
    if args.cuda_graphs:
        parser.error("module NVTX hooks require eager mode; drop --cuda-graphs")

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
        enforce_eager=True,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
    )
    tokenizer = llm.get_tokenizer()
    prompt_ids = build_prompt_ids(tokenizer, args.input_tokens)
    params = SamplingParams(
        temperature=0, max_tokens=args.output_tokens, ignore_eos=True
    )
    prompt = {"prompt_token_ids": prompt_ids}
    for _ in range(args.warmup):
        llm.generate([prompt], params, use_tqdm=False)
    torch.cuda.synchronize()

    labels, hooks = instrument_modules(llm)
    try:
        # nsys only records between cudaProfilerStart and stop, so the NVTX
        # range must be pushed after start() and popped before stop().
        torch.cuda.profiler.start()
        torch.cuda.nvtx.range_push("measured_single_request")
        start = time.perf_counter()
        try:
            result = llm.generate([prompt], params, use_tqdm=False)[0]
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
        finally:
            torch.cuda.nvtx.range_pop()
            torch.cuda.profiler.stop()
    finally:
        for hook in hooks:
            hook.remove()

    output = result.outputs[0]
    report = {
        "schema": "week02.modules.v1",
        "model": args.model,
        "gpu": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "vllm_version": vllm.__version__,
        "cuda_version": torch.version.cuda,
        "input_tokens": len(result.prompt_token_ids),
        "output_tokens": len(output.token_ids),
        "warmup_requests": args.warmup,
        "enforce_eager": True,
        "prefix_caching": False,
        "chunked_prefill": False,
        "module_labels": dict(sorted(labels.items())),
        "elapsed_seconds": elapsed,
        "note": (
            "Profiler capture can distort timing; use week01 baselines for "
            "latency. NVTX labels aggregate across layers by module suffix."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
