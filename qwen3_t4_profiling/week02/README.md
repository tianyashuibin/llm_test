# Week 02 / 阶段 2：理解执行流程与带宽模型

**目标：从 kernel 名称走到模型与系统原因。**（对应 [PROJECT_PLAN.md](../PROJECT_PLAN.md) 阶段 2）

核心问题：单请求 decode 的 GEMV 为什么受 DRAM 带宽限制？热点 kernel 分别属于哪个模块？量化后残留的长 GEMV 为什么值得关注？

## 目录内容

| 文件 | 用途 |
|---|---|
| `profile_modules.py` | 给 Qwen3 的 Linear / Embedding / lm_head 模块挂 NVTX range，配合 nsys 把 GPU kernel 映射到模块 |
| `nsys_timeline.py` | 解析 nsys sqlite：kernel 时间线、GPU 空隙、按 NVTX range（模块）汇总 kernel 时间与次数 |
| `bandwidth_model.py` | 建立 `t >= max(FLOPs/计算吞吐, DRAM bytes/带宽)` 模型，对比实测 TPOT，给出有效带宽与利用率 |
| `ncu_lm_head.sh` | 定点补采 lm_head GEMV 的 DRAM 读写字节、时间、L2 命中率与时钟（指标以 T4/NCU 版本为准） |
| `run_week02.sh` | 一键入口：`test` / `modules` / `timeline` / `ncu` / `model` / `all` |
| `EXECUTION_FLOW.md` | 执行流程记录模板（请求→引擎→scheduler→model runner→forward→KV cache→采样） |
| `MODULE_KERNEL_MAP.md` | 模块—kernel 映射表模板 |
| `BANDWIDTH_MODEL.md` | 带宽估算与实测对照记录模板 |
| `tests/test_week02.py` | 本地单元测试（不需要 GPU） |

默认 Python：`/home/miaohy/.venvs/vllm-cu130/bin/python`（可用 `PYTHON_BIN` 覆盖）。输出写入 `../results/week02/`。

## 执行步骤（在 T4 机器上）

```bash
cd qwen3_t4_profiling/week02

# 0. 本地自检（任意机器）
bash run_week02.sh test

# 1. 带模块 NVTX 上下文的 nsys 采集（FP16 eager，一次 generate，输入 256 输出 128）
bash run_week02.sh modules

# 2. 导出 sqlite 并分析：模块—kernel 映射、时间线、GPU 空隙
bash run_week02.sh timeline

# 3. 定点补采 lm_head GEMV 的 DRAM 字节量等指标
#    先用 nsys 统计确认 decode 阶段该 kernel 的实例序号，再设置 LAUNCH_SKIP
bash run_week02.sh ncu

# 4. 带宽模型：对比 week01 实测 TPOT（默认读取 ../results/week01/online_fp16_c1.json）
bash run_week02.sh model
```

## 交付物清单

- [ ] 执行流程图：`EXECUTION_FLOW.md`（基于实际安装的 vLLM 0.32.0 源码核对文件名/类名）
- [ ] 模块—kernel 映射表：`MODULE_KERNEL_MAP.md`（由 `profile_modules.py` + `nsys_timeline.py` 输出填入）
- [ ] 代表性时间线：prefill 与 decode 的 kernel 时间、GPU 空隙、step 时间（`results/week02/timeline_fp16.*`）
- [ ] lm_head DRAM 实测字节量、时间、L2 命中率、时钟（`results/week02/ncu_lm_head.ncu-rep` + 摘录）
- [ ] 带宽估算与实测对照：`BANDWIDTH_MODEL.md`（理论必要字节 vs 实测流量，区分实际/理论字节量）

## 通过条件

1. 能解释单请求 GEMV 为什么受带宽限制（模型下界 + 实测流量/时间对照）。
2. 能解释量化后残留长 GEMV 为什么值得关注（lm_head 是否被量化、其 kernel 时间占比）。
3. 热点实例有模块上下文或形状/调用关联，不是只凭 grid 猜测 Linear 维度。
4. 实际字节量与理论必要字节量分开报告；不用 DRAM 利用率百分比直接推导有效权重带宽。

## 注意事项

- `profile_modules.py` 的 NVTX 模块级 hook 只在 eager 模式有意义；启用 CUDA Graph 后 replay 不会逐模块触发 Python hook，不要用该模式做模块映射。
- `bandwidth_model.py` 只算 decode 的权重/KV 读流量与计算下界；实测 TPOT 来自 week01 无 profiler 在线基线，profiler 数字（NCU replay 时间）不能替代。
- `env.json` 显示 `tie_word_embeddings=true`：lm_head 与 embed_tokens 共享权重，但每个 decode step 计算 logits 仍要读取完整的 151936×2048 权重（约 622 MB FP16）。
