[English](README.md) | **简体中文**

# inferpeak

Scala 3 复刻推理引擎（`org.bytedeco.inferpeak`），复刻 TensorRT-LLM 的架构精髓：**增量 KV Cache、batched prefill、批量 decode、continuous batching scheduler、quant 编解码、experts SLRU、DFlash2 depth model、prism/Qwen/Qwen4/Qwen35/linear-attention 等纯 Scala 复刻模块**，在 Linux/CUDA 上用 JavaCPP PyTorch 2.16 真实执行 Qwen3 生成。

- 纯 Scala 复刻：量化编解码、量化矩阵、连续批调度、Mistral/线性注意力、MoE experts (S-LRU)、DFlash2 深度模型、Vision/Ui/Server/Checkpoint 等（映射表见 `REPLICA_MANIFEST.md`）。
- Tokenizer：nativebridge 手工转译的 Rust `tokenizers`（`org.bytedeco:tokenizers`），缺失时回退 JavaCPP `FastTokenizer`。
- 权重检查：nativebridge `safetensors` + 纯 Scala `Checkpoint`；可选 hf-hub 下载。
- 模型执行：JavaCPP `org.bytedeco:pytorch:2.16.0-1.5.14` 的 `Qwen3ForCausalLM`，ZERO_COPY 绑定 safetensors（311/311），手动融合批量 KV decode。
- **不依赖 inferrax Rust `.so` / `org.bytedeco:inferrax` 构件**，运行时只用开源 JavaCPP + nativebridge 胶水层。

## 快速开始

```bash
# 1) 离线构建（最快，已验证）
./scripts/build.sh

# 2) 纯 Scala 一致性检查（无需 GPU/模型）
./scripts/run-parity.sh        # 期望 ALL_INFERPEAK_PARITY_PASS

# 3) 示例
./scripts/run-example.sh SchedulerQuantExample
./scripts/run-example.sh ChatExample  /home/muller/models/Qwen3-0.6B 128
./scripts/run-example.sh BatchExample /home/muller/models/Qwen3-0.6B 32

# 4) 100 句中文压测（官方 ChatML 模板，batch=20）
./scripts/run-bench.sh /home/muller/models/Qwen3-0.6B 32 100
```

或用 sbt：

```bash
sbt compile
sbt "runMain org.bytedeco.inferpeak.app.main parity"
sbt publishLocal   # 发布到 ~/.m2/repository/org/bytedeco/inferpeak/0.1.0-1.5.14/
```

## 代码示例

单轮对话（必须套官方 Qwen3 ChatML 模板；裸文本贪心会复读，已与 HF 逐 token 对拍）：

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

批量生成（聚合吞吐来源：20 条共享每次权重读取）：

```scala
val prompts = questions.map(q => ChatTemplates.promptForUser(dir, q))
val (answers, genCounts, promptCounts) = pipe.generateBatch(prompts, 32, batchSize = 20)
```

纯 Scala（无 GPU）：

```scala
import org.bytedeco.inferpeak.{Scheduler, QuantFormat, QuantMatrix}
val sch = Scheduler.create(151936, List(151645), 4096, 4, 64, 8)
sch.submit("a", Array(1, 2, 3), 4); sch.plan(); sch.commit(Map("a" -> 10))
val m = QuantMatrix.fromF32(QuantFormat.BF16, 1, 1024, w)
val y = m.matmul(x); m.sqnr(w)
```

更多示例见 [`examples/README.md`](examples/README.md)，API 见 [`doc/API.md`](doc/API.md)。

## 依赖引入（Maven / sbt）

坐标：`org.bytedeco:inferpeak:0.1.0-1.5.14`（Scala 3.8.4 用 `%%` 时为 `inferpeak_3`，与本仓库 `publishLocal` 产物一致），需先在本地仓库预置下表全部 `org.bytedeco:*` 构件（含 **PyTorch 2.16.0-1.5.14**；中央仓库最高仅 2.13，2.15/2.16 为本地构建）。

```xml
<!-- Maven -->
<dependency>
  <groupId>org.bytedeco</groupId>
  <artifactId>inferpeak_3</artifactId>
  <version>0.1.0-1.5.14</version>
</dependency>
<!-- 仓库: <repository><id>local</id><url>file://${user.home}/.m2/repository</url></repository> 或默认 ~/.m2/repository -->
```

```scala
// build.sbt
resolvers ++= Seq(Resolver.mavenLocal)
libraryDependencies += "org.bytedeco" %% "inferpeak" % "0.1.0-1.5.14"
javaOptions ++= Seq("--enable-native-access=ALL-UNNAMED", "-Xmx8g")
Compile / run / fork := true
```

| 构件 | 版本 | 说明 |
|---|---|---|
| `org.bytedeco:inferpeak` | 0.1.0-1.5.14 | 本项目（版本号对齐 inferrax 0.1.0） |
| `org.bytedeco:pytorch` (+`linux-x86_64-gpu`) | 2.16.0-1.5.14 | JavaCPP PyTorch 后端；**只用 gpu classifier**（cpu classifier 与 gpu 重复含 libtorch_cpu/libc10，双载崩溃） |
| `org.bytedeco:tokenizers` (+native) | 0.22.1-1.5.14 | nativebridge Rust tokenizers 转译 |
| `org.bytedeco:safetensors` (+native) | 0.9.0-1.5.14 | nativebridge safetensors 转译 |
| `org.bytedeco:hf-hub` (+native) | 1.1.0-1.5.14 | 可选模型下载 |
| `org.bytedeco:javacpp/openblas/numpy` | 1.5.14 系 | JavaCPP 基础 |
| `org.bytedeco:cuda*` redist | 13.3-9.25-1.5.14 | CUDA 13.3/cuDNN 9.25 运行时库 |

## 压测性能对比（RTX 4060 Laptop 8GB，Qwen3-0.6B，100 句中文，maxNew=32）

| 阶段 | 做法 | 输出 tok/s | 总 tok/s |
|---|---|---:|---:|
| v1 | 每步全序列重算 + 每条 GC | 25.50 | 30.61 |
| v2 | 增量 KV 逐条 decode | 42.47 | 53.11 |
| **最终** | **PyTorch 2.16 + batched prefill + 共享 RoPE + 批量 argmax + 显式 close + ChatML + safetensors FastSafeLoader(copyOut=false) + Tensor 主导 + Accel 融合/paged KV/prefix cache/expert tier/hardware fit** | **988.88** | **1483.62** |

```
prompts_ok=100/100 total_ms=3236 prompt_tokens=1601 out_tokens_approx=3200
throughput_out_tok_s=988.88 / avg_ms_per_prompt=33.9 / ALL_INFERPEAK_BENCH_PASS
```

发布前复验 `results/bench-216-100-final.log`：695.80 tok/s（同机波动区间约 696–946）；最佳日志 `results/bench-216-100-tensor-fast.log`；完整对比与正确性核对见 [`doc/BENCHMARK.md`](doc/BENCHMARK.md)。

## 多引擎串行 GPU 压测 — 7 语言 × 3 个 Qwen 模型（2026-12-25）

RTX 4060 Laptop 8GB · maxNew=32 · 中/英各 100、德/日/俄/西/韩各 50（共 450 条）· 串行单引擎。

![多语言压测曲线](results/i18n-bench/charts.png)

| 模型 | 口径 | inferpeak | llama.cpp | splash | TensorRT-LLM Executor | TensorRT Edge-LLM (Java) |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | batch=1（中文） | **225.34** | 150.43 | 201.61 | **154.13**（conc=1） | **168.0** p50 decode（均值 178.1，TTFT p50 10.4ms） |
| Qwen3-0.6B | batch=20 / conc=8（中文） | 342.39 | 512.25 | 208.18 | **1024.20**（conc=8） | — |
| Qwen3.5-0.8B | batch=1（中文） | N/A¹ | 84.27 | 87.42 | — |
| Qwen2.5-3B | batch=1（中文） | — | 36.46 | 77.84 | — |
| Qwen2.5-3B | batch=20（中文） | — | 300.76 | 74.90 | — |

¹ Inferpeak 0.8B safetensors（`Qwen3_5ForConditionalGeneration`）未处理；3B 无本地 safetensors 权重。TensorRT-LLM Executor（今日重建 KV 引擎，paged KV + in-flight batching）：conc=1 单流 154.47 tok/s（TTFT 207ms），conc=8 聚合 1024.20 tok/s（TTFT 239ms）——此前约 5 tok/s 是无 KV 的 prefill-only 引擎，非资源竞争。
GPT4All：全部 FAIL（`decodePrompt` SIGSEGV）。Inferrax：FAIL（无原生 `.so`）。QVAC：阻塞（缺 `libtvm_ffi.so`）。vLLM 0.6.6 不支持 `Qwen3ForCausalLM`；0.11/SGLang 安装因磁盘空间不足（ENOSPC）未完成。Strata/llmfit 为规划框架，无自有 decode 循环。

**TensorRT Edge-LLM (Java，已修复 2026-12-25)：** Qwen3-0.6B 纯 LLM 引擎（`llm.engine` 23MB，FP16，batch 4/input 1024/KV 2048）经 JavaCPP `ChineseChatBenchmark`（5 会话 × 4 轮，warmup=1/iters=3，maxNew=96 贪心，decode CUDA 图开）：**40 轮计数、输入 10,700 token、TTFT 均值 11.6ms p50 10.4ms p90 15.0ms、decode 均值 5.96ms/tok → 167.8 tok/s（p50 168.0，p90 164.7）**。此前阻塞是 JavaCPP `calloc` 把 libstdc++ SSO `_M_p` 清零 + `unordered_map` 的 `_M_single_bucket` 偏移错误（+40→+48）+ `repetitionPenalty` disp8 编码写错——用二进制补丁修 `libjniRuntime.so` 分配器（tensorrt-edge-llm-java 仓 `scripts/patch_jni_ctors.py`）。日志：`results/i18n-bench/logs/edge-qwen3-0.6b-zh-formal.log`。注：此处 Edge 是单流多轮口径，不是 batch=20 聚合，勿与 conc=8 的 1024 tok/s 混比。
7 语言全表、CSV 与日志见 [`results/i18n-bench/REPORT.md`](results/i18n-bench/REPORT.md)、[`results/i18n-bench/RESULTS.md`](results/i18n-bench/RESULTS.md)、[`results/i18n-bench/results.csv`](results/i18n-bench/results.csv)。

## 目录

```text
src/main/scala/org/bytedeco/inferpeak/      引擎本体 + 各复刻模块，app/Main.scala 为 parity/bench 入口
examples/                                   Chat/Batch/SchedulerQuant 可运行示例
doc/                                        API.md / BENCHMARK.md / BUILD_AND_RUN.md
scripts/                                    build.sh / run-bench.sh / run-parity.sh / run-example.sh
results/                                    历史压测日志（以 bench-216-100-tensor-fast.log 为最终口径）
REPLICA_MANIFEST.md                         inferrax Rust 模块 -> Scala 文件映射
```

构建细节、排错（双载 fallback、残 jar、nvshmem 等）见 [`doc/BUILD_AND_RUN.md`](doc/BUILD_AND_RUN.md)。

## License

MIT（见 `LICENSE`）
> **双口径说明（真实数字）：** ~989 tok/s（0.6B）是 **batch=20 聚合吞吐**，不是单流速度。单流（batch=1，融合原生引擎 `libinferpeak_fused.so`）：Qwen3-0.6B **274.11 out tok/s**（total 411.26，116.7 ms/条，输出为正常 `<think>` 中文），Qwen3-VL-2B 文本-only 108.06 out tok/s（输出仍乱码——mRoPE 未处理，速度仅反映计算吞吐）。PyTorch eager 单流基线为 106.79 / 57.35。batch=20 聚合：988.88 / 759.37。日志：`results/bench-fusedW-*.log`、`results/bench-real-*.log`；见 `doc/BENCHMARK.md`。
