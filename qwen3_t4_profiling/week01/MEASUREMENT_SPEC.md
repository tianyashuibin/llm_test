# 测量口径说明（Week 01）

## 1. 两类数字不能混用

| 来源 | 类型 | 用途 |
|---|---|---|
| `profile_single_request.py` + `run.sh systems/compute` + Nsight/NCU | profiler 数字（有 replay/追踪开销） | kernel 时间占比、模块—kernel 映射、机制解释 |
| `benchmark_offline.py` | 无 profiler 实际延迟（离线引擎） | 延迟/吞吐基线、A/B 对比 |
| `benchmark_online.py` | 无 profiler 实际延迟（HTTP streaming 客户端） | TTFT、TPOT、并发窗口吞吐 |

结论和简历数字只使用无 profiler 实测结果。

## 2. 固定条件

- 硬件：单张 NVIDIA T4；每次测量前确认无其他 GPU 进程。
- 软件：记录 `env.json` 中的驱动、CUDA、PyTorch、vLLM、transformers 版本与模型 revision。
- 模型执行：`dtype=half`，`tensor_parallel_size=1`，`enable_prefix_caching=False`，`enable_chunked_prefill=False`，默认 `enforce_eager=True`（`--cuda-graphs` 才启用 Graph）。
- 负载：输入固定 `--input-tokens`（chat template + 固定问题 + 填充），输出 `--output-tokens`，`temperature=0`、`ignore_eos=True` 强制长度。
  - 该填充输入**仅用于性能实验，不能用于质量评估**；质量评估另用真实文本。
- 预热：每配置先 `--warmup` 轮不计入统计。
- 重复：默认 20 轮；波动大或相邻配置差异小于噪声时增加样本（如 40 轮）。比较两个配置时交替执行 A/B（分别启动进程，轮流各跑若干轮）以避免温度/时钟漂移造成假收益。
- GPU 状态：每轮前后记录 `nvidia-smi` 的温度、功耗、SM/显存时钟、利用率；若波动明显，可加 `--pause` 或考虑固定时钟并记录。

## 3. 指标定义

### 离线（`benchmark_offline.py`）

- `elapsed_seconds`：`llm.generate(batch 个相同请求)` + `torch.cuda.synchronize()` 的墙钟时间。
- `latency_seconds_per_request`：离线 batch 内各请求同步完成，记为 `elapsed_seconds`（不是在线单请求延迟）。
- `output_tokens_per_second_including_prefill`：`batch × output_tokens / elapsed_seconds`，**包含 prefill**。
- `output_tokens_per_second_per_request`：`output_tokens / elapsed_seconds`（单请求口径，同样包含 prefill）。
- 统计：每配置对逐轮值给出 `median / mean / p95 / min / max / stdev`（P95 为线性插值，同 `numpy.percentile`）。

### 在线（`benchmark_online.py`）

- `ttft_seconds`：请求发出 → 首个非空文本 chunk 到达（客户端观测，近似服务端 TTFT）。
- `latency_seconds`：请求发出 → 流结束（`[DONE]`）。
- `tpot_seconds`：`(end - first_token_time) / (output_tokens - 1)`；**首个 token 后的剩余 token 数为分母**，首个 token 由 TTFT 覆盖。
- `decode_tokens_per_second`：`(output_tokens - 1) / (end - first_token_time)`。
- `output_tokens`：优先取服务端 `usage.completion_tokens`（`stream_options.include_usage`）；若服务端不返回，则退化为文本 chunk 计数并标记 `output_tokens_source=chunk_count_approx`（文本 chunk 不等于 token，仅作近似）。
- 并发：`--concurrency N` 为闭环固定并发，N 个 worker 同时开始、各跑 `--rounds` 次；窗口吞吐 `output_tokens_per_second_window = 总输出 token / 整个测量窗口时间`。

## 4. 稳定性判据（Week 01 通过条件）

- 同一配置 20 轮：报告 median 与 P95，并记录 min/max 与 stdev；若 `(p95 - min) / median` 或相邻轮差异显著，先排查温度/时钟/其他负载再决定是否加样本。
- 剩余波动来源需在结果中写明：GPU 温度/降频、共享机器其他负载、首次加载/编译残留、系统调度噪声等。

## 5. 结果文件

- JSON：`metadata`（配置与版本）+ `summary` + 逐轮原始数据（离线为 `experiments[].rounds`，在线为 `requests`）。
- CSV：逐轮一行，便于绘图与二次统计。
- 每条结果应可关联到：实验 id、git commit、配置、模型 revision、环境、warmup/重复次数、token 数、batch/并发、指标、是否使用 profiler。
