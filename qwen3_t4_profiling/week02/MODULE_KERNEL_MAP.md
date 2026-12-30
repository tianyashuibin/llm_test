# 模块—kernel 映射表（Week 02）

数据来源：`bash run_week02.sh modules` 生成的 `results/week02/modules_fp16.nsys-rep` 与
`bash run_week02.sh timeline` 生成的 `results/week02/timeline_fp16.{json,csv}`。

## 映射表（待填）

| kernel 名称 | 实例数 | 总时间 (ms) | 占比 | 模块（NVTX 标签 / 形状证据） | prefill/decode | 证据 |
|---|---|---|---|---|---|---|
| `gemvx::kernel...__half`（长实例） | | | | 待确认：`lm_head`（151936×2048） | decode | 待确认 |
| `gemvx::kernel...__half`（短实例） | | | | 待确认：QKV/O/MLP Linear | decode | 待确认 |
| `kernel_unified_attention` | | | | attention | | |
| `fused_add_rms_norm_kernel` | | | | RMSNorm | | |
| `act_and_mul_kernel` | | | | SiLU-and-mul | | |
| `rotary_embedding_kernel` | | | | RoPE | | |
| `reshape_and_cache_kernel_flash` | | | | KV cache 写入 | | |
| 其他 | | | | | | |

## 形状/调用关联（避免只凭 grid 猜测）

- lm_head 形状：`vocab_size × hidden_size = 151936 × 2048`，FP16 权重约 622 MB；`tie_word_embeddings=true` 时与 embed_tokens 共享权重，但 decode 每个 step 仍需读取完整矩阵。
- 若 `nsys_timeline.py` 的 `by_nvtx_range` 中 `lm_head` 标签下出现长 GEMV，则直接证明该 kernel 对应 lm_head；否则用形状/调用栈交叉验证。
- 记录本机 T4 上 `TRITON_ATTN` 对应的 attention kernel 名称。

## 量化后残留长 GEMV（后续阶段用）

- 待确认：GPTQ-Int8 checkpoint 的量化覆盖范围（是否包含 lm_head），以及 Marlin 与 FP16 gemvx 的 dispatch。
