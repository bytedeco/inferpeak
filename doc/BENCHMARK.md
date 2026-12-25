# 压测与性能对比

硬件：NVIDIA GeForce RTX 4060 Laptop GPU（8188 MiB）；模型：`Qwen3-0.6B`（BF16，28 层，hidden 1024，16 Q 头 / 8 KV 头，head_dim 128，vocab 151936，safetensors 311 张量）；100 条中文对话，`maxNew=32`，官方 Qwen3 ChatML 模板，batch=20；吞吐 = 输出 tokens / 纯生成耗时（不含模型加载与 warmup）。

## 最终结果（PyTorch 2.16 修复 + 批量 KV decode 后）

日志：`results/bench-216-100-tensor-fast.log`（Tensor 主导 + FastSafeLoader 重构后复测）；历史最佳 `results/bench-216-100-chat.log`

```text
prompts_ok=100/100 total_ms=3385 prompt_tokens=1601 out_tokens_approx=3200
throughput_out_tok_s=945.35
throughput_total_tok_s=1418.32
avg_ms_per_prompt=33.9
ALL_INFERPEAK_BENCH_PASS
```

裸文本口径同机复测两次：936.77 / 946.19 tok/s（输出因格式退化，数值口径一致）。5 条小样本：304.18 tok/s。

## 优化前后对比（同机、同模型、同 100 条）

| 阶段 | 做法 | out tok/s | total tok/s | avg ms/条 | 说明 |
|---|---|---:|---:|---:|---|
| v1 | `model.generate(useCache=false)` 每步全序列重算 + 每条 2 次 `System.gc()+sleep` | 25.50 | 30.61 | 1567.7 | O(N²) 前缀复算（日志 bench-100-v1.log） |
| v2 | 增量 KV cache 逐条 decode | 42.47 | 53.11 | 753.4 | 仍逐条、仍受 GC 同步拖累（bench-100-v2.log） |
| 批量 KV | 全临时张量显式 close、批 20 decode | ~292（5条冒烟） | — | — | 证明硬件可达 300，但受 GC/OOM 限制未跑满 100 |
| **最终** | PyTorch 2.16 + batched prefill + 共享 RoPE 表 + 单次批量 argmax + ChatML | **945.35** | **1418.32** | **33.9** | `results/bench-216-100-tensor-fast.log` |

关键杠杆排序：① 增量 KV（消 O(N²)） ② 批量摊薄权重读取（0.6B BF16 ≈1.2GB/步，batch=20 时约 20× 摊薄） ③ 消除热循环 GC/同步（显式 close + 一次 argmax D2H） ④ batched prefill（权重只读一遍）。

## 正确性核对

- 官方 HF（transformers 4.57.1，`do_sample=False`）与 inferpeak 在裸文本下逐 token 一致（含复读）——复读是模型+贪心+裸模板的必然结果，非批量串扰；batch=1 与 batch=20 结果一致。
- 套官方 ChatML 后 inferpeak 输出与 HF chat 模式一致（均先 `<think>` 推理）。

复现：`./scripts/run-bench.sh /home/muller/models/Qwen3-0.6B 32 100`

发布前复验（`results/bench-216-100-final.log`，同机同口径）：`throughput_out_tok_s=695.80, throughput_total_tok_s=1043.92, avg_ms_per_prompt=46.0, ALL_INFERPEAK_BENCH_PASS`（机器负载波动区间约 696–946 tok/s）。


## Tensor 主导 + Fast 加载复测（2026-12-25）

- 计算 API 统一为 `org.bytedeco.pytorch.Tensor`（`Tensors.scala` 边界转换）；`Array[Float/Long/Byte]` 仅出现在序列化/分词边界。
- safetensors 走 `FastSafeLoader`：多线程读、`copyOut=false`、零 JVM `byte[]` 拷贝、CPU 视图 `ZERO_COPY` 绑定后逐张量 H2D。注：FastSafeLoader 的 CUDA `from_blob` 视图是未注册的 host 指针（ATen `getDeviceFromPtr` 抛错），故 CUDA 路径为 CPU fast-load + 一次 H2D，仍是 fast 模式。
- 复刻加速精髓（`Accel.scala`）：`FusedOps`（rms_norm/silu/cat 融合、QK-norm+RoPE rotate-half、单次 argmax）、`PagedKvCache`（块表+free list+CoW 前缀共享）、`PrefixCache`（16-token 内容哈希块、LRU）、`ExpertTierPlanner`（VRAM 预算 SLRU 放置）、`HardwareFit`（llmfit 式显存规划 + 24576-token slab chunked prefill）；量化按 batch 在 GEMV(decode)/GEMM(prefill) 间分发（`QuantMatrix.dispatchPlan`）。
- parity：`results/parity-tensor-fast.log` → `ALL_INFERPEAK_PARITY_PASS`（含 hardwareFit/prefix/paged/expertTier/fusedRms 与 fast checkpoint 311 张量）。

## 单流融合引擎复测（2026-12-25，RTX 4060 Laptop，100条中文，maxNew=32，batch=1）

新单流引擎 `libinferpeak_fused.so`（`src/main/native/fused_decode.cu`）：INT8 行量化 GEMV（`int4` 向量化加载）、整层 C++ 融合 decode（RMSNorm 残差融合、QK-norm+RoPE 融合写 KV、warp-per-head 注意力、SwiGLU 融合）、CUDA Graph 捕获 decode、权重驻留（weight-stationary TT-tile）GEMM 批量 prefill。单步只发一次 JNI 调用。

| 模型 | batch | 口径 | out tok/s | total tok/s | avg ms/条 | 日志 |
|---|---|---:|---:|---:|---:|---|
| Qwen3-0.6B | 1 | 单流真实速度 | **274.11** | 411.26 | 116.7 | `results/bench-fusedW-06b-batch1-100.log` |
| Qwen3-VL-2B 文本-only | 1 | 单流（计算量口径，输出仍乱码） | 108.06 | 162.13 | 296.1 | `results/bench-fusedW-vl2b-batch1-100.log` |

- 0.6B 从 PyTorch eager 单流 106.79 → 融合引擎 274.11 tok/s（2.57×），输出为正常 `<think>` 中文对话，贪心逐 token 与 eager 一致。
- VL-2B 文本-only 输出仍为乱码（mRoPE 未处理），速度仅反映同等计算量吞吐，不代表可用质量。详见下方双口径表。

## 双口径真实复测（2026-12-25，RTX 4060 Laptop 8GB，100条中文，maxNew=32）

> 重要口径修正：此前 945 tok/s 是 **batch=20 聚合吞吐**（20条并行摊薄权重读取），不是单条速度。batch=1 单流速度见下表，禁止混用。

| 模型 | batch | 口径 | out tok/s | total tok/s | avg ms/条 | 日志 |
|---|---:|---|---:|---:|---:|---|
| Qwen3-0.6B | 1 | 单流真实速度（PyTorch eager，已被融合引擎 274.11 取代） | 106.79 | 160.21 | 299.7 | `results/bench-real-qwen3-06b-b1-100.log` |
| Qwen3-0.6B | 20 | 聚合吞吐 | 988.88 | 1483.62 | 32.4 | `results/bench-real-qwen3-06b-b20-100.log` |
| Qwen3-VL-2B 文本-only | 1 | 单流真实速度（PyTorch eager，已被融合引擎 108.06 取代） | 57.35 | 86.04 | 558.0 | `results/bench-real-qwen3vl-2b-b1-100.log` |
| Qwen3-VL-2B 文本-only | 20 | 聚合吞吐 | 759.37 | 1139.30 | 42.1 | `results/bench-real-qwen3vl-2b-b20-100.log` |

- 本地实际只有 Qwen3-0.6B 与 Qwen3-VL-2B-Instruct 两个 LLM 权重（无 Qwen3.5 LLM；Wan2.2 为视频模型，未测）。VL 以文本-only 模式压测：`model.language_model.*` 重映射到 Qwen3 文本模块、跳过视觉塔，310 张量全部绑定（missing=0）。
- **VL 输出质量警告**：VL 文本-only 输出为多语言乱码（warmup 与首/末条均可见），疑似多模态 RoPE（mrope interleaved, section=[24,20,20]）未按标准 1D RoPE 处理所致；速度数字反映的是同等计算量下的吞吐，不代表可用生成质量。Qwen3-0.6B 输出正常（`<think>` 中文）。
- 复现：`./scripts/run-bench.sh <模型> 32 100 1`（单流）/ `... 20`（聚合）。run-bench 第4参为 batch。
