# 带宽模型与实测对照（Week 02）

模型：`t >= max(FLOPs / 可持续计算吞吐, DRAM bytes / 可持续带宽)`，另列 launch、同步、调度成本。

运行：`bash run_week02.sh model`（默认读取 week01 在线基线 TPOT 中位数 25.62 ms，context_len=256）。
输出：`results/week02/bandwidth_model.json`。

## 理论必要字节（batch=1，单 decode token）

- 线性层权重（28 层 QKV/O/MLP）：待填（由 `linear_params × 2 B`）
- lm_head 权重（151936 × 2048，FP16）：约 622 MB（与 embed_tokens 共享，但每步仍需读取）
- KV cache 读取（context_len=256，2 × 28 × 8 × 128 × 256 × 2 B）：约 29 MB
- 合计最小 DRAM 字节：待填
- FLOPs（线性 + attention）：待填

## 下界与实测对照

| 项目 | 值 |
|---|---|
| 权重读取字节（理论必要） | 待填 |
| KV 读取字节 | 待填 |
| 总 DRAM 字节（理论必要） | 待填 |
| 计算下界 t_compute（65 TFLOPS） | 待填 |
| 访存下界 t_mem（320 GB/s） | 待填 |
| 下界 t = max(...) | 待填 |
| 实测 TPOT（week01 在线中位，无 profiler） | 25.62 ms |
| 实测 / 下界 | 待填 |
| 有效带宽 = 必要字节 / 实测 TPOT | 待填 |
| 有效带宽占峰值 320 GB/s | 待填 |

## 实际字节量 vs 理论必要字节量

- 理论必要字节量：见上表。
- 实际字节量：来自 `bash run_week02.sh ncu` 的 `dram__bytes_read.sum` / `dram__bytes_write.sum`（lm_head 实例）。
- 若实际 >> 必要，调查重复读取或额外流量；若接近，说明瓶颈已到必要流量下的带宽上限。
- 注意：不能用 DRAM 利用率百分比（如 96%）直接推导有效权重带宽；也不能把 NCU replay 时间当作无 profiler 延迟。

## 结论（待填）

- 单请求 decode 是否受 DRAM 带宽限制：
- 量化后残留长 GEMV 为什么值得关注：
- 尚未计入的成本（kernel launch、CPU/调度空隙、采样等）：
