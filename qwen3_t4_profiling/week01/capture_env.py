"""Capture the fixed environment manifest for week01 (JSON).

Records GPU/driver, CUDA/torch/vLLM/transformers versions, Nsight tool
versions, relevant env vars, and each model's resolved snapshot revision and
config.json fields (including quantization_config if present).

Usage:
    python capture_env.py --output ../results/week01/env.json
"""

import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

# Week01 main line starts from FP16 Qwen3-1.7B; add quantized repos later via
# --models Qwen/Qwen3-1.7B-GPTQ-Int8 etc.
DEFAULT_MODELS = ["Qwen/Qwen3-1.7B"]

ENV_KEYS = [
    "CUDA_VISIBLE_DEVICES",
    "VLLM_USE_V1",
    "VLLM_ATTENTION_BACKEND",
    "VLLM_ENABLE_V1_MULTIPROCESSING",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "PYTHONPATH",
]


def run_command(cmd, timeout=20):
    try:
        out = subprocess.check_output(
            cmd, text=True, stderr=subprocess.STDOUT, timeout=timeout
        )
        return {"command": cmd, "returncode": 0, "output": out.strip()}
    except FileNotFoundError:
        return {"command": cmd, "returncode": None, "output": "not found"}
    except subprocess.CalledProcessError as exc:
        return {
            "command": cmd,
            "returncode": exc.returncode,
            "output": (exc.output or "").strip(),
        }
    except subprocess.TimeoutExpired:
        return {"command": cmd, "returncode": None, "output": "timeout"}


def python_versions():
    info = {"python": sys.version, "platform": platform.platform()}
    for name in ("torch", "vllm", "transformers", "huggingface_hub"):
        try:
            module = __import__(name)
            info[f"{name}_version"] = getattr(module, "__version__", "unknown")
            if name == "torch":
                info["torch_cuda_version"] = getattr(module.version, "cuda", None)
                try:
                    if module.cuda.is_available():
                        info["gpu_name"] = module.cuda.get_device_name(0)
                        info["gpu_capability"] = ".".join(
                            str(x) for x in module.cuda.get_device_capability(0)
                        )
                except Exception as exc:  # pragma: no cover - depends on host
                    info["cuda_query_error"] = repr(exc)
        except Exception as exc:
            info[f"{name}_version"] = f"unavailable: {exc!r}"
    return info


def model_manifest(repo_id):
    entry = {"repo_id": repo_id}
    try:
        from huggingface_hub import snapshot_download

        allow = [
            "config.json",
            "generation_config.json",
            "tokenizer_config.json",
        ]
        try:
            local_dir = snapshot_download(repo_id, allow_patterns=allow)
        except Exception:
            # Fall back to the existing local HF cache when offline.
            local_dir = snapshot_download(
                repo_id, allow_patterns=allow, local_files_only=True
            )
        entry["snapshot_path"] = local_dir
        parts = Path(local_dir).parts
        if "snapshots" in parts:
            idx = parts.index("snapshots")
            if idx + 1 < len(parts):
                entry["revision"] = parts[idx + 1]
        config_path = Path(local_dir) / "config.json"
        if config_path.exists():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            keep = (
                "model_type",
                "architectures",
                "hidden_size",
                "num_hidden_layers",
                "vocab_size",
                "torch_dtype",
                "quantization_config",
                "tie_word_embeddings",
            )
            entry["config"] = {k: config[k] for k in keep if k in config}
    except Exception as exc:
        entry["error"] = repr(exc)
    return entry


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    parser.add_argument(
        "--attention-backend",
        default=None,
        help="attention backend printed in vLLM startup log, e.g. TRITON_ATTN",
    )
    parser.add_argument("--output", type=Path, default=Path("results/week01/env.json"))
    args = parser.parse_args(argv)

    manifest = {
        "schema": "week01.env.v1",
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python": python_versions(),
        "env_vars": {k: os.environ.get(k) for k in ENV_KEYS},
        "nvidia_smi_gpu": run_command(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,temperature.gpu,"
                "power.draw,clocks.sm,clocks.mem,clocks.max.sm,clocks.max.mem",
                "--format=csv,noheader",
            ]
        ),
        "nvidia_smi_list": run_command(["nvidia-smi", "-L"]),
        "nvidia_smi_query": run_command(["nvidia-smi", "-q", "-d", "CLOCK,POWER"]),
        "nsys_version": run_command(["nsys", "--version"]),
        "ncu_version": run_command(["ncu", "--version"]),
        "nvcc_version": run_command(["nvcc", "--version"]),
        "attention_backend": args.attention_backend,
        "models": [model_manifest(m) for m in args.models],
        "notes": [
            "Attention backend: pass --attention-backend from the vLLM startup log "
            "(T4, compute capability 7.5: FA2 unavailable, observed TRITON_ATTN).",
            "Record which checkpoint/revision and quantization_config are actually loaded.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
