# Serial GPU i18n benchmark — final report (2026-12-25)

Hardware: RTX 4060 Laptop 8GB · maxNew=32 · zh/en=100, de/ja/ru/es/ko=50 (450 prompts) · serial, one engine at a time.
Full tables: `RESULTS.md` · raw numbers: `results.csv` (141 rows) · curves: `charts.png` · raw logs: `logs/`.
Priority re-test confirmed: TensorRT-LLM Executor (KV-cache) conc=1 **154 tok/s**, conc=8 **1024 tok/s aggregate** — the earlier ~5 tok/s was the prefill-only fixed-512 engine (`ZhChatBenchmark`, full recompute per token), not contention.

## Headline (output tok/s)

| Model | Mode | inferpeak | llama.cpp | splash | TensorRT-LLM Executor |
|---|---|---:|---:|---:|---:|
| Qwen3-0.6B | batch=1 (zh) | **225.34** | 150.43 | 201.61 | **154.13** (conc=1) |
| Qwen3-0.6B | batch=20 / conc=8 (zh) | 342.39 | 512.25 | 208.18 | **1024.20** (conc=8) |
| Qwen3.5-0.8B | batch=1 (zh) | N/A¹ | 84.27 | 87.42 | — |
| Qwen2.5-3B | batch=1 (zh) | — | 36.46 | 77.84 | — |
| Qwen2.5-3B | batch=20 (zh) | — | 300.76 | 74.90 | — |

¹ Inferpeak 0.8B safetensors: `Qwen3_5ForConditionalGeneration` not handled (“mat2 is on cpu…”); GGUF path used for other engines. Inferpeak 3B: no local safetensors weights — N/A.

Full 7-language × 3-model × batch tables are in `RESULTS.md`; curves in `charts.png`.

## TensorRT-LLM (rebuilt KV engine, 2026-12-25)

- Engine rebuilt today: `/home/muller/qwen3_0.6b_kv_engine/rank0.engine` (1.2GB, 28-layer GPTAttention fp16, 158.9s).
- `ZhChatExecutorBenchmark` (Paged KV + block reuse, in-flight batching, CUDA graph): conc=1 100/100, 20.76s, **154.13 tok/s agg / 154.47 per-stream**, TTFT 207ms; conc=8 100/100, 3.12s, **1024.20 tok/s agg / 134.14 per-stream**, TTFT 239ms, VRAM peak 4.6GB. Logs: `logs/trtllm-executor-qwen3-0.6b-zh-conc{1,8}-clean.log`.
- Slow path for contrast: `ZhChatBenchmark` on `qwen3-0.6b-full.engine` (no KV cache, fixed seq 512): 5.53 tok/s, 180–208ms/token — architectural ceiling, not contention (clean re-run: `logs/trtllm-qwen3-0.6b-zh-conc1-clean.log`).

## Blockers (audited, no fabricated numbers)

| Engine | Status | Evidence |
|---|---|---|
| tensorrt-edge-llm (Edge-LLM) | **BLOCKED** — `libjniRuntime.so: undefined symbol __fatbinwrap_…talkerMLPKernels…`; MLIR symbols (`_mlir_gemm_ampere_*`, 174–327 undef/lib) have no definition in any jar `.so`/upstream `.a`/`.o`; `libedgellm_jnicudart.so` itself unloadable | `logs/edge-qwen3-vl2b-zh-direct.log` |
| qvac-grid | **BLOCKED** — `libtvm_ffi.so` absent everywhere on host | `logs/qvac-qwen3-0.6b-smoke.log` |
| vLLM | **BLOCKED** — 0.6.6 installed OK in `trtllm` env but `Qwen3ForCausalLM not supported`; 0.11.0 install failed ENOSPC (disk 100%, 2.3G free) | `logs/vllm-qwen3-0.6b-smoke.log`, `logs/vllm011-install.log` |
| SGLang | **NOT RUN** — not installed in any conda env; install would replace torch/numpy and needs several GB free | install dry-run audit |
| gpt4all | **FAIL (all 42 cells)** — SIGSEGV in `llamamodel-mainline-cuda.so LLModel::decodePrompt` after ~10 prompts | `logs/gpt4all-*-b1.log` |
| inferrax | **FAIL** — jar has no `.so` (`libinferrax_jni` not found) | `logs/inferrax-qwen3-0.6b-zh-b1.log` |
| strata / llmfit | **N/A** — planning/sizing frameworks, no own decode loop (llmfit delegates to providers) | `audit/blockers.txt` |

Disk note: root filesystem at 100% (2.3G free) throughout — vLLM 0.11 / SGLang installs could not complete; re-run them after freeing space.
