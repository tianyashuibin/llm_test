# Week 01 / 阶段 1：测量体系与基线

**目标：测量可信，后续收益可比较。**（对应 [PROJECT_PLAN.md](../PROJECT_PLAN.md) 阶段 1）

## 目录内容

| 文件 | 用途 |
|---|---|
| `capture_env.py` | 采集环境清单（GPU/驱动/CUDA/PyTorch/vLLM/Nsight/模型 revision 与量化配置）→ `env.json` |
| `benchmark_offline.py` | 离线 vLLM 重复测量，**不挂 profiler**；支持 batch、逐轮输出、中位数/P95/min/max；可选 GPU 温度/功耗/时钟采样 |
| `benchmark_online.py` | 对运行中的 vLLM OpenAI 兼容服务做 streaming 测量：TTFT、请求延迟、TPOT、并发窗口吞吐 |
| `common.py` | 统计函数与固定 token 长度 prompt 构造（与 `profile_single_request.py` 同源） |
| `run_week01.sh` | 一键入口：`env` / `offline` / `online` / `test` / `all` |
| `MEASUREMENT_SPEC.md` | 测量口径说明（哪些是 profiler 数字、哪些是真实延迟） |
| `tests/test_week01.py` | 本地单元测试（不需要 GPU） |

基线结果记录见 [../analysis/week01_baseline.md](../analysis/week01_baseline.md)。

输出默认写入 `../results/week01/`（`results/` 已在 `.gitignore` 中；需要提交时单独保留 `env.json` 和口径说明）。

## 执行步骤（在 T4 机器上）

默认使用 Python 环境 `/home/miaohy/.venvs/vllm-cu130/bin/python`（可用 `PYTHON_BIN` 覆盖）；`benchmark_online.py` 依赖 `transformers`，也请用该环境运行。

```bash
cd qwen3_t4_profiling/week01

# 0. 本地逻辑自检（任意机器）
bash run_week01.sh test

# 1. 记录环境清单（先确认无其他 GPU 负载）
bash run_week01.sh env --attention-backend TRITON_ATTN

# 2. 离线无 profiler 基线：FP16, batch=1, 输入 256, 输出 128, 预热 3 轮 + 20 轮
bash run_week01.sh offline

#    可选：稳定性不足时加样本 / 降温间隔 / 扫 batch
bash run_week01.sh offline --rounds 40 --pause 2
bash run_week01.sh offline --batch 1,2,4 --rounds 20

# 3. 在线 streaming 基线（另开终端启动服务，见 benchmark_online.py 文件头）
bash run_week01.sh online
```

## 交付物清单

- [x] 环境清单：`results/week01/env.json`（含 GPU/驱动/CUDA/torch/vLLM 版本、模型 revision、量化配置；attention backend = TRITON_ATTN（T4 计算能力 7.5，FA2 不可用；启动日志补记））
- [x] 离线基线脚本：`benchmark_offline.py`，输出 `offline_fp16_b1.json` + `.csv`（逐轮原始数据）
- [x] 在线 streaming 脚本：`benchmark_online.py`，输出 `online_fp16_c1.json` + `.csv`
- [x] 测量口径说明：`MEASUREMENT_SPEC.md`
- [x] 稳定性记录：同一配置 20 轮的中位数、P95、min/max，及剩余波动来源（温度/时钟/其他负载）

## 通过条件

1. 同一配置多次结果稳定；若不稳定，记录温度/时钟/其他进程等来源。
2. 明确区分：`profile_single_request.py` + Nsight/NCU 输出是 **profiler 数字**；`benchmark_offline.py` / `benchmark_online.py` 输出是 **无 profiler 的实际延迟**。
3. 输出 tokens/s 标明是否包含 prefill；TPOT 分母为输出 token 数减 1。

## 与现有脚本的关系

`profile_single_request.py`（根目录）继续用于 Nsight 采集（`run.sh systems/compute`）；week01 的性能基线**不复用**它，因为它内置 `torch.cuda.profiler.start/stop` 与 NVTX，会扭曲时间。
