# 执行流程记录（Week 02）

> 以实际安装的 vLLM 0.32.0 源码为准核对文件名与类名；下面“待确认”处需在 T4 机器上打开对应源文件确认后填写。
> 源码位置示例：`/home/miaohy/.venvs/vllm-cu130/lib/python3.12/site-packages/vllm/`

## 1. 模型 forward 路径（Qwen3-1.7B，FP16）

```text
Qwen3ForCausalLM
  └─ Qwen3Model
       ├─ embed_tokens (与 lm_head 共享权重, tie_word_embeddings=true)
       ├─ 28 × Qwen3DecoderLayer
       │    ├─ input_layernorm (RMSNorm)
       │    ├─ self_attn: q_proj / k_proj / v_proj → q_norm / k_norm → RoPE → attention(TRITON_ATTN) → o_proj
       │    ├─ post_attention_layernorm (RMSNorm)
       │    └─ mlp: gate_proj / up_proj → SiLU-and-mul → down_proj
       └─ final norm
  └─ lm_head (Linear, vocab 151936 × hidden 2048, 约 622 MB FP16)
```

待确认项（打开安装版本源码核对）：

- [ ] 模型文件：`vllm/model_executor/models/qwen3.py`（类名、forward 顺序）
- [ ] QKV 是否合并（`qkv_proj` / `QKVParallelLinear`）以及实际模块名
- [ ] lm_head 是 `ParallelLMHead` 还是普通 `Linear`，是否量化
- [ ] RoPE / RMSNorm / SiLU-and-mul 使用的 kernel 与融合情况

## 2. 请求与引擎流程（V1 引擎）

```text
HTTP / LLM.generate
  → LLMEngine.add_request / step
  → Scheduler（每步形成 token batch；prefill 与 decode 的调度）
  → ModelRunner（prepare inputs、KV cache 管理、forward）
  → Sampler（temperature=0 / greedy）
  → 输出 token → 请求完成
```

待确认项（以 vLLM 0.32.0 实际文件为准）：

- [ ] 入口：`vllm/v1/engine/llm_engine.py` / `core.py` / `core_client.py`
- [ ] 调度：`vllm/v1/core/sched/scheduler.py`（类名、每步 batch 的构造）
- [ ] 执行：`vllm/v1/worker/gpu_model_runner.py`、`gpu_worker.py`
- [ ] KV cache：`vllm/v1/core/kv_cache_manager.py`、`vllm/v1/worker/block_table.py`（或实际路径）
- [ ] 采样：`vllm/v1/sample/sampler.py`
- [ ] 实际模块名与形状可用 `profile_modules.py` 输出的 `module_labels` 核对

## 3. 时间线（代表性 step）

数据来源：`results/week02/timeline_fp16.json` + `timeline_fp16.csv`（由 `profile_modules.py` 采集、`nsys_timeline.py` 解析）。

| 项目 | Prefill | Decode（每步） | 说明 |
|---|---|---|---|
| 整个 step 时间 | 待填 | 待填 | NVTX range / CPU 时间线 |
| GPU kernel 总时间 | 待填 | 待填 | `total_kernel_ms` |
| GPU 空隙 | 待填 | 待填 | `gpu_gap_ms` 及占 span 比例 |
| 主要 kernel | 待填 | 待填 | 见 `top_kernels` |
| 热点模块 | 待填 | 待填 | 见 `by_nvtx_range` |

记录口径：

- 上述数字来自 nsys 采集（有 profiler/追踪开销），只用于**机制解释与 kernel 占比**，不作为实际延迟。
- 实际延迟以 week01 无 profiler 基线为准（在线 TPOT 中位 25.62 ms/token，离线 3.50 s/请求）。
- prefill 与 decode 的区分：按 kernel 实例数/形状/时间线位置识别（例如 decode 每步重复 28 层的 GEMV）。

## 4. 模块—kernel 映射证据

见 [MODULE_KERNEL_MAP.md](MODULE_KERNEL_MAP.md)。每条映射需给出 NVTX 模块标签或形状/调用关联，不能只凭 grid 猜测。

## 5. 请求路径结论（待填）

- prefill 阶段主要耗时：
- decode 阶段主要耗时：
- GPU 空隙来源（CPU 调度 / 同步 / 采样 / 其他）：
