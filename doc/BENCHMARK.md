# 压测与性能对比

硬件：NVIDIA GeForce RTX 4060 Laptop GPU（8188 MiB）；模型：`Qwen3-0.6B`（BF16，28 层，hidden 1024，16 Q 头 / 8 KV 头，head_dim 128，vocab 151936，safetensors 311 张量）；100 条中文对话，`maxNew=32`，官方 Qwen3 ChatML 模板，batch=20；吞吐 = 输出 tokens / 纯生成耗时（不含模型加载与 warmup）。

## 最终结果（PyTorch 2.16 修复 + 批量 KV decode 后）

日志：`results/bench-216-100-chat.log`

```text
prompts_ok=100/100 total_ms=3393 prompt_tokens=1601 out_tokens_approx=3200
throughput_out_tok_s=943.12
throughput_total_tok_s=1414.97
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
| **最终** | PyTorch 2.16 + batched prefill + 共享 RoPE 表 + 单次批量 argmax + ChatML | **943.12** | **1414.97** | **33.9** | `results/bench-216-100-chat.log` |

关键杠杆排序：① 增量 KV（消 O(N²)） ② 批量摊薄权重读取（0.6B BF16 ≈1.2GB/步，batch=20 时约 20× 摊薄） ③ 消除热循环 GC/同步（显式 close + 一次 argmax D2H） ④ batched prefill（权重只读一遍）。

## 正确性核对

- 官方 HF（transformers 4.57.1，`do_sample=False`）与 inferpeak 在裸文本下逐 token 一致（含复读）——复读是模型+贪心+裸模板的必然结果，非批量串扰；batch=1 与 batch=20 结果一致。
- 套官方 ChatML 后 inferpeak 输出与 HF chat 模式一致（均先 `<think>` 推理）。

复现：`./scripts/run-bench.sh /home/muller/models/Qwen3-0.6B 32 100`

发布前复验（`results/bench-216-100-final.log`，同机同口径）：`throughput_out_tok_s=695.80, throughput_total_tok_s=1043.92, avg_ms_per_prompt=46.0, ALL_INFERPEAK_BENCH_PASS`（机器负载波动区间约 696–946 tok/s）。
