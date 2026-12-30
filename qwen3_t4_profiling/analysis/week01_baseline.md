# Week 01 基线记录：测量体系与基线（阶段 1）

所有数字均为**无 profiler 实测**，原始数据位于 `results/week01/`。

## 环境（`results/week01/env.json`）

| 项目 | 值 |
|---|---|
| GPU | Tesla T4（compute capability 7.5，15360 MiB） |
| 驱动 | 580.178.04 |
| CUDA / torch | CUDA 13.0 / torch 2.13.0+cu130 |
| vLLM / transformers | 0.32.0 / 5.19.0 |
| Nsight Systems / Compute | 2025.3.2.474 / 2025.3.1.0 |
| 模型 | `Qwen/Qwen3-1.7B`，revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| 模型 config | hidden 2048，28 层，vocab 151936，`torch_dtype=bfloat16`（加载时转为 FP16），`tie_word_embeddings=true`，无量化配置 |
| Attention backend | `TRITON_ATTN`（T4 计算能力 7.5，FA2 不可用） |
| 执行模式 | `enforce_eager=true`（无 CUDA Graph / torch.compile），prefix caching 与 chunked prefill 关闭 |

固定负载：chat template + 固定问题 + 填充至输入 256 token；`temperature=0`、`ignore_eos=True` 强制输出 128 token；`max_model_len=1024`、`gpu_memory_utilization=0.7`。

## 离线基线（`benchmark_offline.py`，FP16，batch=1，预热 3 + 20 轮）

原始数据：`results/week01/offline_fp16_b1.{json,csv}`

| 指标 | 中位数 | 均值 | P95 | min | max | stdev |
|---|---|---|---|---|---|---|
| 单请求延迟 (s) | 3.502 | 3.509 | 3.550 | 3.479 | 3.609 | 0.029 |
| 输出吞吐含 prefill (tok/s) | 36.55 | 36.48 | 36.72 | 35.46 | 36.79 | 0.29 |

- 延迟口径：`llm.generate` + `torch.cuda.synchronize()` 的墙钟时间，包含 prefill 与 CPU/调度开销；吞吐 = 128 / 延迟，**包含 prefill**。
- 稳定性：`(P95 - min) / median ≈ 2.0%`；第 0 轮偏慢（3.609 s，约 +3%），其余轮次在 3.48–3.55 s。
- GPU 状态：温度 41→46 °C；SM 时钟 1590→1560/1575 MHz；显存时钟恒定 5000 MHz；功耗 50–75 W（T4 功耗上限 70 W）。
- 剩余波动来源：首轮残余预热效应、SM 时钟小幅回落、功耗波动；温度远未到降频阈值。

## 在线基线（`benchmark_online.py`，streaming 客户端，并发 1，20 轮）

原始数据：`results/week01/online_fp16_c1.{json,csv}`；20/20 成功，`output_tokens_source=usage`（服务端 `completion_tokens`）。

| 指标 | 中位数 | 均值 | P95 | min | max | stdev |
|---|---|---|---|---|---|---|
| TTFT (s) | 0.0541 | 0.0621 | 0.0642 | 0.0532 | 0.2097 | 0.0348 |
| 请求延迟 (s) | 3.307 | 3.320 | 3.373 | 3.265 | 3.502 | 0.049 |
| TPOT (s/token) | 0.02562 | 0.02565 | 0.02598 | 0.02529 | 0.02608 | 0.0002 |
| decode 吞吐 (tok/s) | 39.04 | 38.99 | 39.38 | 38.34 | 39.54 | 0.30 |

- TPOT 分母为 `output_tokens - 1 = 127`（首个 token 由 TTFT 覆盖）。
- 窗口吞吐（整个窗口总输出 token / 窗口时间）：`2560 / 66.39 s = 38.56 tok/s`。
- 第 0 轮 TTFT 明显偏高（0.210 s），其余轮次约 0.053–0.055 s，属于首轮残余预热；请求延迟中位数扣除第 0 轮为 3.306 s。

## 离线 vs 在线口径差异

- 离线中位 3.502 s（36.55 tok/s 含 prefill）比在线中位 3.307 s（TPOT 25.62 ms，约 39.0 tok/s）慢约 0.19 s（约 5.7%）。
- 原因：离线路径把请求同步提交到进程内引擎并等待整批完成，计时包含 Python/调度/同步开销且无法拆出 prefill；在线服务端流式返回，TTFT 仅约 54 ms，decode 段可单独测量。
- 因此离线数字用于同配置 A/B 对照，在线数字用于 TTFT/TPOT 与后续并发实验；两者不可直接混比。

## 通过条件对照

- [x] 同一配置 20 轮结果稳定，已列出波动来源。
- [x] 明确 profiler 数字（`profile_single_request.py` + Nsight/NCU）与无 profiler 实际延迟（本文件）的边界。
- [x] tokens/s 注明包含 prefill；TPOT 分母为输出 token 数减 1。
