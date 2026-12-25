**English** | [简体中文](README.zh-CN.md)

# inferpeak

A Scala 3 replica inference engine (`org.bytedeco.inferpeak`) that adopts the core architecture of TensorRT-LLM — **incremental KV cache, batched prefill, batched decode, a continuous-batching scheduler, quantization codecs, MoE expert S-LRU caching, the DFlash2 depth model, and pure-Scala reimplementations of prism / Qwen / Qwen4 / Qwen35 / linear-attention and related modules** — while executing real Qwen3 generation on Linux/CUDA via JavaCPP PyTorch 2.16.

- Pure-Scala replications: quantization codecs, quant matrices, continuous-batching scheduler, Mistral/linear-attention helpers, MoE experts (S-LRU), DFlash2 depth model, Vision/Ui/Server/Checkpoint, and more (see the module mapping in [`REPLICA_MANIFEST.md`](REPLICA_MANIFEST.md)).
- Tokenization: the nativebridge hand-transpiled Rust `tokenizers` crate (`org.bytedeco:tokenizers`), falling back to the JavaCPP `FastTokenizer` when unavailable.
- Checkpoint inspection: nativebridge `safetensors` plus the pure-Scala `Checkpoint`; optional model download via `hf-hub`.
- Model execution: JavaCPP `org.bytedeco:pytorch:2.16.0-1.5.14` (`Qwen3ForCausalLM`), ZERO_COPY binding of safetensors weights (311/311 tensors), with a hand-written fused batched KV decode.
- **No dependency on the inferrax Rust `.so` / `org.bytedeco:inferrax` artifacts** — at runtime it only uses the open-source JavaCPP stack and the nativebridge glue layer.

## Quick start

```bash
# 1) Offline build (fastest, verified)
./scripts/build.sh

# 2) Pure-Scala parity check (no GPU/model needed)
./scripts/run-parity.sh        # expects ALL_INFERPEAK_PARITY_PASS

# 3) Examples
./scripts/run-example.sh SchedulerQuantExample
./scripts/run-example.sh ChatExample  /home/muller/models/Qwen3-0.6B 128
./scripts/run-example.sh BatchExample /home/muller/models/Qwen3-0.6B 32

# 4) 100-prompt Chinese benchmark (official ChatML template, batch=20)
./scripts/run-bench.sh /home/muller/models/Qwen3-0.6B 32 100
```

Or with sbt:

```bash
sbt compile
sbt "runMain org.bytedeco.inferpeak.app.main parity"
sbt publishM2   # publishes to ~/.m2/repository/org/bytedeco/inferpeak_3/0.1.0-1.5.14/
```

## Code examples

Single-turn chat (the official Qwen3 ChatML template is mandatory; raw-text feeding under greedy decoding degenerates into repetition — verified token-for-token against HuggingFace transformers):

```scala
import java.nio.file.Path
import org.bytedeco.inferpeak.{ChatTemplates, QwenPipeline}

val dir = Path.of("/home/muller/models/Qwen3-0.6B")
val pipe = new QwenPipeline(dir)
pipe.open()
try {
  val q = "请解释什么是人工智能，用通俗的语言。"
  val prompt = ChatTemplates.promptForUser(dir, q)
  println(pipe.generateText(prompt, 128))
} finally pipe.close()
```

Batched generation (the source of aggregate throughput: 20 prompts share every weight read):

```scala
val prompts = questions.map(q => ChatTemplates.promptForUser(dir, q))
val (answers, genCounts, promptCounts) = pipe.generateBatch(prompts, 32, batchSize = 20)
```

Pure Scala (no GPU):

```scala
import org.bytedeco.inferpeak.{Scheduler, QuantFormat, QuantMatrix}
val sch = Scheduler.create(151936, List(151645), 4096, 4, 64, 8)
sch.submit("a", Array(1, 2, 3), 4); sch.plan(); sch.commit(Map("a" -> 10))
val m = QuantMatrix.fromF32(QuantFormat.BF16, 1, 1024, w)
val y = m.matmul(x); m.sqnr(w)
```

See [`examples/README.md`](examples/README.md) for runnable examples and [`doc/API.md`](doc/API.md) for the API reference.

## Dependencies (Maven / sbt)

Coordinates: `org.bytedeco:inferpeak:0.1.0-1.5.14` (with Scala 3.8.4 and `%%` this resolves to `inferpeak_3`, matching this repo's `publishM2` artifact). All `org.bytedeco:*` artifacts in the table below must be pre-installed in your local Maven repository (including **PyTorch 2.16.0-1.5.14**; Maven Central only goes up to 2.13 while 2.15/2.16 are local builds).

```xml
<!-- Maven -->
<dependencies>
  <dependency>
    <groupId>org.bytedeco</groupId>
    <artifactId>inferpeak_3</artifactId>
    <version>0.1.0-1.5.14</version>
  </dependency>
</dependencies>
<!-- Repository: <repository><id>local</id><url>file://${user.home}/.m2/repository</url></repository> (or the default ~/.m2/repository) -->
```

```scala
// build.sbt
resolvers ++= Seq(Resolver.mavenLocal)
libraryDependencies += "org.bytedeco" %% "inferpeak" % "0.1.0-1.5.14"
javaOptions ++= Seq("--enable-native-access=ALL-UNNAMED", "-Xmx8g")
Compile / run / fork := true
```

| Artifact | Version | Description |
|---|---|---|
| `org.bytedeco:inferpeak` | 0.1.0-1.5.14 | This project (version aligned with inferrax 0.1.0) |
| `org.bytedeco:pytorch` (+`linux-x86_64-gpu`) | 2.16.0-1.5.14 | JavaCPP PyTorch backend; **use the gpu classifier only** (the cpu classifier duplicates `libtorch_cpu`/`libc10` with the gpu jar and crashes on double registration) |
| `org.bytedeco:tokenizers` (+native) | 0.22.1-1.5.14 | nativebridge transpilation of the Rust tokenizers crate |
| `org.bytedeco:safetensors` (+native) | 0.9.0-1.5.14 | nativebridge transpilation of the Rust safetensors crate |
| `org.bytedeco:hf-hub` (+native) | 1.1.0-1.5.14 | Optional model download |
| `org.bytedeco:javacpp/openblas/numpy` | 1.5.14 series | JavaCPP foundations |
| `org.bytedeco:cuda*` redist | 13.3-9.25-1.5.14 | CUDA 13.3 / cuDNN 9.25 runtime libraries |

## Benchmark comparison (RTX 4060 Laptop 8GB, Qwen3-0.6B, 100 Chinese prompts, maxNew=32)

| Stage | Approach | Output tok/s | Total tok/s |
|---|---|---:|---:|
| v1 | Full-sequence recompute every step + GC per prompt | 25.50 | 30.61 |
| v2 | Incremental KV cache, one prompt at a time | 42.47 | 53.11 |
| **Final** | **PyTorch 2.16 + batched prefill + shared RoPE tables + batched argmax + explicit close + ChatML + safetensors FastSafeLoader(copyOut=false) + Tensor-first + Accel fused/paged-KV/prefix-cache/expert-tier/hardware-fit** | **988.88** | **1483.62** |

```text
prompts_ok=100/100 total_ms=3236 prompt_tokens=1601 out_tokens_approx=3200
throughput_out_tok_s=988.88 / avg_ms_per_prompt=33.9 / ALL_INFERPEAK_BENCH_PASS
```

Pre-publish re-verification `results/bench-216-100-final.log`: 695.80 tok/s (same-machine fluctuation range ≈ 696–946); best log `results/bench-216-100-tensor-fast.log`. See [`doc/BENCHMARK.md`](doc/BENCHMARK.md) for the full comparison and correctness checks.

## Multi-engine serial GPU benchmark — 7 languages × 3 Qwen models (2026-12-25)

RTX 4060 Laptop 8GB · maxNew=32 · zh/en=100, de/ja/ru/es/ko=50 (450 prompts) · serial, one engine at a time.

![i18n benchmark curves](results/i18n-bench/charts.png)

| Model | Mode | inferpeak | llama.cpp | splash | TensorRT-LLM Executor | TensorRT Edge-LLM (Java) |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | batch=1 (zh) | **225.34** | 150.43 | 201.61 | **154.13** (conc=1) | **168.0** p50 decode (178.1 mean, TTFT p50 10.4ms) |
| Qwen3-0.6B | batch=20 / conc=8 (zh) | 342.39 | 512.25 | 208.18 | **1024.20** (conc=8) | — |
| Qwen3.5-0.8B | batch=1 (zh) | N/A¹ | 84.27 | 87.42 | — |
| Qwen2.5-3B | batch=1 (zh) | — | 36.46 | 77.84 | — |
| Qwen2.5-3B | batch=20 (zh) | — | 300.76 | 74.90 | — |

¹ Inferpeak 0.8B safetensors (`Qwen3_5ForConditionalGeneration`) not handled; 3B has no local safetensors weights. TensorRT-LLM Executor (rebuilt KV engine, paged KV + in-flight batching): conc=1 154.47 tok/s per-stream (TTFT 207ms), conc=8 1024.20 tok/s aggregate (TTFT 239ms) — the earlier ~5 tok/s was the prefill-only no-KV-cache engine.
GPT4All: FAIL all cells (SIGSEGV in `decodePrompt`). Inferrax: FAIL (no native `.so`). QVAC: BLOCKED (`libtvm_ffi.so` absent). vLLM 0.6.6: `Qwen3ForCausalLM` unsupported; 0.11/SGLang install blocked by disk ENOSPC. Strata/llmfit: planning frameworks, no decode loop.

**TensorRT Edge-LLM (Java, FIXED 2026-12-25):** Qwen3-0.6B pure LLM engine (`llm.engine` 23MB, FP16, batch 4/input 1024/KV 2048) via JavaCPP `ChineseChatBenchmark` (5 conversations × 4 turns, warmup=1/iters=3, maxNew=96 greedy, decode CUDA graphs on): **40 counted turns, 10,700 input tokens, TTFT mean 11.6ms p50 10.4ms p90 15.0ms, decode mean 5.96ms/tok → 167.8 tok/s (p50 168.0, p90 164.7)**. Earlier blocker was JavaCPP `calloc` zeroing libstdc++ SSO `_M_p` + wrong `unordered_map` `_M_single_bucket` offset (+40→+48) + `repetitionPenalty` disp8 encoding bug — fixed by binary-patching `libjniRuntime.so` allocators (`scripts/patch_jni_ctors.py` in tensorrt-edge-llm-java repo). Log: `results/i18n-bench/logs/edge-qwen3-0.6b-zh-formal.log`. Note: Edge here is single-stream multi-turn (not batch=20 aggregate); do not conflate with conc=8 1024 tok/s.
Full 7-language tables, CSV and logs: [`results/i18n-bench/REPORT.md`](results/i18n-bench/REPORT.md), [`results/i18n-bench/RESULTS.md`](results/i18n-bench/RESULTS.md), [`results/i18n-bench/results.csv`](results/i18n-bench/results.csv).

## Repository layout

```text
src/main/scala/org/bytedeco/inferpeak/      Engine core + replicated modules; app/Main.scala is the parity/bench entry point
examples/                                   Runnable Chat/Batch/SchedulerQuant examples
doc/                                        API.md / BENCHMARK.md / BUILD_AND_RUN.md
scripts/                                    build.sh / run-bench.sh / run-parity.sh / run-example.sh
results/                                    Historical benchmark logs (bench-216-100-tensor-fast.log is the reference result)
REPLICA_MANIFEST.md                         inferrax Rust module -> Scala file mapping
```

Build details and troubleshooting (duplicate fallback registration, truncated jar, nvshmem, etc.) are in [`doc/BUILD_AND_RUN.md`](doc/BUILD_AND_RUN.md).

## License

MIT (see `LICENSE`)
> **Dual-caliber note (honest numbers):** ~989 tok/s (0.6B) is **batch=20 aggregate throughput**, not single-stream. Single-stream (batch=1, fused native engine `libinferpeak_fused.so`): Qwen3-0.6B **274.11 out tok/s** (411.26 total, 116.7 ms/prompt, coherent `<think>` Chinese output), Qwen3-VL-2B text-only 108.06 out tok/s (output still garbled — mRoPE not yet handled; speed reflects compute throughput only). PyTorch eager single-stream baseline was 106.79 / 57.35. Batch=20 aggregate: 988.88 / 759.37. Logs: `results/bench-fusedW-*.log`, `results/bench-real-*.log`; see `doc/BENCHMARK.md`.
