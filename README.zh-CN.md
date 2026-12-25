[English](README.md) | **简体中文**

# inferpeak

Scala 3 复刻推理引擎（`org.bytedeco.inferpeak`），模仿 inferrax 的架构精髓：**增量 KV Cache、batched prefill、批量 decode、continuous batching scheduler、quant 编解码、experts SLRU、DFlash2 depth model、prism/Qwen/Qwen4/Qwen35/linear-attention 等纯 Scala 复刻模块**，在 Linux/CUDA 上用 JavaCPP PyTorch 2.16 真实执行 Qwen3 生成。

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
import org.bytedeco.inferpeak.QwenPipeline

val pipe = new QwenPipeline(Path.of("/home/muller/models/Qwen3-0.6B"))
pipe.open()
try {
  val q = "请解释什么是人工智能，用通俗的语言。"
  val prompt = s"<|im_start|>user\n$q<|im_end|>\n<|im_start|>assistant\n"
  println(pipe.generateText(prompt, 128))
} finally pipe.close()
```

批量生成（聚合吞吐来源：20 条共享每次权重读取）：

```scala
val prompts = questions.map(q => s"<|im_start|>user\n$q<|im_end|>\n<|im_start|>assistant\n")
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

> **Dual-caliber note (honest numbers):** the ~989 tok/s figure for Qwen3-0.6B is **batch=20 aggregate throughput**, not single-stream speed. Single-stream (batch=1): Qwen3-0.6B **106.79 out tok/s**, Qwen3-VL-2B text-only **57.35 out tok/s** (100 real Chinese prompts, maxNew=32, RTX 4060 Laptop). Batch=20 aggregate: 988.88 / 759.37. Logs: `results/bench-real-*.log`; see `doc/BENCHMARK.md`. VL text-only output is currently garbled (mRoPE not yet handled) — its speed reflects compute throughput only.
