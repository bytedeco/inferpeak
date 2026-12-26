# 我们用一个 Scala 3 推理引擎，做了一次「软件领域的登月」

> **副标题**：从 25 tok/s 到 989 tok/s，从「套壳质疑」到全栈自研——inferpeak 的真实工程记录、全部口径与 H200 / B300 推演
>
> 适合公众号发布 · 全文数据均可在开源仓库逐行复现

---

## 一、先说结论：这不是一次「封装」，而是一次「复刻并超越」

2026 年 12 月，我们在一台 **RTX 4060 Laptop 8GB** 笔记本显卡上，用 **Scala 3.8.4** 写出的推理引擎 **inferpeak**，跑出了下面这些真实数字（100 条中文问答，`Qwen3-0.6B`，`maxNew=32`）：

- **单流真实速度：274.11 output tok/s**（融合 CUDA 引擎 `libinferpeak_fused.so`，输出为正常 `<think>` 中文对话）
- **batch=20 聚合吞吐：988.88 output tok/s / 1483.62 total tok/s**（100/100 全部通过）
- 同一张卡上，作为对照实测的 llama.cpp 单流 **150.43 tok/s**、splash **201.61 tok/s**、TensorRT-LLM Executor conc=1 **154.13 tok/s**、TensorRT Edge-LLM（Java）单流多轮 decode **167.8 tok/s**

很多人看到「Scala 做的推理引擎」，第一反应是：*是不是把 PyTorch / llama.cpp 用 JNI 包了一层？是不是又一个 CLI wrapper？*

答案是：**不是。**

inferpeak 做的事情，是把一个现代大模型推理引擎的**调度器、KV 缓存、量化体系、连续批处理、前缀复用、checkpoint 解析、chat 模板、多模态管线、乃至单 token 的 CUDA 融合 kernel**，一层一层用 Scala 3 重新实现了一遍，并且用真实 GPU 压测和逐 token 对拍来验证自己。

这篇文章我们不喊口号，只讲三件事：**它到底自己写了什么、它到底跑出了什么、它对 Java / Scala 3 生态意味着什么。**

---

## 二、为什么不是「套壳」，也不是 wrapper / CLI

判断一个项目是不是套壳，有一个最简单的标准：**把外部引擎拿掉，它还剩什么？**

如果拿掉 vLLM，只剩一个 HTTP 服务；拿掉 llama.cpp，只剩一个命令行参数解析器——那就是 wrapper。而 inferpeak 拿掉底层张量计算库之后，依然是一个包含 **8,600+ 行 Scala 3 源码 + 872 行自写 CUDA C++ kernel** 的完整推理系统。

### 1. 逐模块复刻，且做了逐项 parity 对拍

我们对照 inferrax-fork 的 Rust 引擎，按模块建立了完整的复刻映射（`REPLICA_MANIFEST.md`），每一个模块都有明确的一致性验证范围：

| 引擎核心模块 | Scala 3 实现 | 复刻并验证的内容 |
|---|---|---|
| `checkpoint.rs` | `Checkpoint.scala` | 分片 safetensors、dense/affine/native 行、linear、expert S-LRU、EOS、summary；在真实 Qwen3-0.6B 上 **311/311 张量全部绑定** |
| `scheduler.rs` | `Scheduler.scala` | 连续批处理 `submit/plan/commit/cancel`、前缀缓存 LRU、多模态最长公共前缀、快照裁剪、lookahead 计数器 |
| `quant.rs` | `QuantFormat.scala` / `QuantMatrix.scala` | **12 种量化格式**、`fromF32/fromBf16/fromRawPlanes`、反量化、matmul、SQNR、按 batch 在 GEMV/GEMM 间分发 |
| `experts.rs` / `dflash2.rs` | `MistralExpertsDflash.scala` | 双段 S-LRU 驱逐、DFlash2 深度模型、Mistral5 的 rmsNorm/route/convolve/decay/gatedNorm |
| `qwen.rs` / `qwen4.rs` / `qwen35.rs` | `Qwen.scala` / `Qwen4.scala` / `Qwen35.scala` | rmsNorm、convolve、deltaStep、rotate、ShortConv planes、NGrams、normOffset 约定检测 |
| `linear.rs` / `prefill.rs` / `swiglu.rs` | `Linear.scala` / `LinearAttention.scala` | layoutChecked、prefill slab 规划、deltaLogBytes、线性注意力 |
| `prism.rs` / `vision.rs` / `server.rs` / `ui.rs` | `Prism.scala` / `Vision.scala` / `Server.scala` / `Ui.scala` | signed Hadamard 正逆变换、mrope/smartResize、显存分层、统计与可视化 |

这不是「调一个 API」，而是**把系统的骨架重新画了一遍**。一致性检查 `./scripts/run-parity.sh` 输出 `ALL_INFERPEAK_PARITY_PASS`，可以与 HuggingFace `transformers`（`do_sample=False`）在裸文本下做到**逐 token 一致**。

### 2. 自研的加速层：不是调库，是重写热点路径

`Accel.scala` 与 `Tensors.scala` 里是我们自己写的推理加速核心：

- **`FusedOps`**：RMSNorm、SwiGLU MLP、QK-Norm + RoPE rotate-half、单次 argmax 的融合实现；
- **`PagedKvCache`**：块表 + free list + CoW 前缀共享，解决多轮对话和历史复用的显存碎片；
- **`PrefixCache`**：16-token 内容哈希块 + LRU；
- **`ExpertTierPlanner` / `HardwareFit`**：显存预算驱动的专家 S-LRU 放置、显存规划与 24576-token slab chunked prefill；
- **Tensor-first + 零拷贝权重加载**：计算路径统一为 `org.bytedeco.pytorch.Tensor`，safetensors 走 `FastSafeLoader(copyOut=false)`，CPU 视图 `ZERO_COPY` 绑定后逐张量 H2D，**JVM 堆内不产生 `byte[]` 拷贝**；
- **热循环显式释放**：每个临时 Tensor `close()`，热路径里没有 `System.gc()`，把 GC 从关键延迟路径里彻底赶出去。

### 3. 最后连 CUDA kernel 都自己写了

为了让单流速度真正打上去，我们写了 `src/main/native/fused_decode.cu`（872 行）并编译成 `libinferpeak_fused.so`：

- **每次 decode 只发 1 次 JNI 调用**：28 层全部在 C++ 里跑完，没有逐算子 JNI 往返；
- **INT8 逐行量化 GEMV**（`int4` 向量化加载）：decode 是带宽瓶颈，INT8 相比 BF16 直接把权重读取字节数减半；
- **整层融合**：RMSNorm 残差融合、QK-Norm+RoPE 融合写 K-major KV、warp-per-head 注意力、SwiGLU 融合、INT8 lm_head GEMV + GPU 端 argmax（token 根本不离开设备）；
- **CUDA Graph 捕获 decode**：消除每步 launch 开销；
- **weight-stationary TT-tile GEMM** 做批量 prefill。

这一套东西，和「`pip install vllm` 然后写个 prompt」完全是两个物种。

### 4. 诚实地说明边界

我们也绝不吹牛：底层张量计算依赖 **JavaCPP PyTorch 2.16**（CUDA 13.3 / cuDNN 9.25 红分发包），分词与 safetensors 使用 nativebridge 转译的 Rust crate，**不加载任何 inferrax Rust `.so`**。我们复刻的是**推理引擎本身**（调度、缓存、量化、执行路径与融合 kernel），而不是去手写一个 cuBLAS 或重新造一块 GPU。这是工程上的第一性原理，不是妄想。

---

## 三、性能吞吐：全部口径摊开讲

> 我们吃过一次「口径混淆」的亏，所以现在所有数字都严格区分 **单流** 与 **聚合**，并附原始日志路径。

### 1. 从 25 tok/s 到 989 tok/s：优化杠杆的真实记录

同一台 RTX 4060 Laptop、同一个 Qwen3-0.6B、同样 100 条中文、`maxNew=32`：

| 阶段 | 做法 | out tok/s | 说明 |
|---|---|---:|---|
| v1 | 每步全序列重算 + 每条 GC | **25.50** | O(N²) 前缀复算 |
| v2 | 增量 KV cache 逐条 decode | **42.47** | 仍逐条、仍被 GC 拖累 |
| 批量 KV | 显式 close + batch=20 | **~292**（5 条冒烟） | 证明硬件可达 300+ |
| Tensor-first 最终 | PyTorch 2.16 + batched prefill + 共享 RoPE + 单次批量 argmax + 零拷贝 safetensors + Accel | **988.88** | `results/bench-216-100-tensor-fast.log` |

四个关键杠杆，按顺序：① 增量 KV 消灭 O(N²)；② batch=20 摊薄每步 1.2GB 权重读取（20×）；③ 消灭热循环 GC 与同步；④ batched prefill 让权重只读一遍。

### 2. 双口径真实速度（100 条中文，`maxNew=32`）

| 模型 | batch | 口径 | out tok/s | total tok/s | 日志 |
|---|---:|---|---:|---:|---|
| **Qwen3-0.6B** | 1 | **单流真实速度**（融合引擎） | **274.11** | 411.26 | `bench-fusedW-06b-batch1-100.log` |
| Qwen3-0.6B | 1 | PyTorch eager 基线（已被取代） | 106.79 | 160.21 | `bench-real-qwen3-06b-b1-100.log` |
| **Qwen3-0.6B** | 20 | **聚合吞吐** | **988.88** | 1483.62 | `bench-real-qwen3-06b-b20-100.log` |
| Qwen3-VL-2B 文本-only | 1 | 单流（计算量口径*） | 108.06 | 162.13 | `bench-fusedW-vl2b-batch1-100.log` |
| Qwen3-VL-2B 文本-only | 20 | 聚合吞吐* | 759.37 | 1139.30 | `bench-real-qwen3vl-2b-b20-100.log` |

\* VL-2B 文本-only 输出仍为乱码（mRoPE 未处理），速度只反映同等计算量吞吐，**不代表可用质量**。我们把这条也照实写进 README，不藏。

### 3. 7 语言 × 3 模型 × 多引擎串行同机对比

RTX 4060 Laptop 8GB，maxNew=32，中/英各 100 条、德/日/俄/西/韩各 50 条，共 450 条，串行单引擎、无资源竞争：

| 模型 | 口径 | inferpeak | llama.cpp | splash | TensorRT-LLM Executor | TensorRT Edge-LLM (Java) |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | batch=1（中文） | **225.34** | 150.43 | 201.61 | 154.13 (conc=1) | **168.0** p50 decode（TTFT p50 10.4ms） |
| Qwen3-0.6B | batch=20 / conc=8（中文） | 342.39 | 512.25 | 208.18 | **1024.20** (conc=8) | — |
| Qwen3.5-0.8B | batch=1（中文） | — | 84.27 | 87.42 | — | — |
| Qwen2.5-3B | batch=1（中文） | — | 36.46 | 77.84 | — | — |
| Qwen2.5-3B | batch=20（中文） | — | 300.76 | 74.90 | — | — |

> 顺带一提：表中那个「Edge-LLM 阻塞」曾经是真的——JavaCPP 的 `calloc` 把 libstdc++ SSO 字符串的 `_M_p` 清零、加上 `unordered_map::_M_single_bucket` 偏移错误和 `repetitionPenalty` 的 disp8 编码 bug，引发了一连串 `SIGSEGV` / `double free`。我们后来对 `libjniRuntime.so` 的 16 个分配器做了二进制补丁，最终跑通了 40 轮多轮对话、10,700 输入 token、TTFT 均值 11.6ms、decode **167.8 tok/s**。这就是「不绕过去，而是打穿它」的工程态度。

完整七语言表格、CSV 与 450 条原始日志在 `results/i18n-bench/`，曲线图见 `results/i18n-bench/charts.png`。

![7 语言 × 3 模型多引擎压测曲线](../results/i18n-bench/charts.png)

---

## 四、怎么用：三行代码起一个引擎

### 单轮对话（Scala 3）

```scala
import java.nio.file.Path
import org.bytedeco.inferpeak.{ChatTemplates, QwenPipeline}

val dir = Path.of("/home/muller/models/Qwen3-0.6B")
val pipe = new QwenPipeline(dir)
pipe.open()   // 自动选 CUDA/CPU，ZERO_COPY 绑定 311/311 张量
try {
  val q = "请解释什么是人工智能，用通俗的语言。"
  val prompt = ChatTemplates.promptForUser(dir, q)
  println(pipe.generateText(prompt, 128))
} finally pipe.close()
```

> 注意：必须使用官方 ChatML 模板（`ChatTemplates.promptForUser`），裸文本 + 贪心会复读——这一点我们已经与 HF 逐 token 对拍确认。

### 批量生成（吞吐来源）

```scala
val prompts = questions.map(q => ChatTemplates.promptForUser(dir, q))
val (answers, genCounts, promptCounts) =
  pipe.generateBatch(prompts, 32, batchSize = 20)
```

### 纯 Scala 的调度器与量化矩阵（连 GPU 都不需要）

```scala
import org.bytedeco.inferpeak.{Scheduler, QuantFormat, QuantMatrix}

val sch = Scheduler.create(151936, List(151645), 4096, 4, 64, 8)
sch.submit("a", Array(1, 2, 3), 4)
val feeds = sch.plan()
val events = sch.commit(Map("a" -> 10))

val m = QuantMatrix.fromF32(QuantFormat.BF16, 1, 1024, w)
val y = m.matmul(x)
```

### Maven / sbt 接入

```scala
// build.sbt
resolvers ++= Seq(Resolver.mavenLocal)
libraryDependencies += "org.bytedeco" %% "inferpeak" % "0.1.0-1.5.14"
javaOptions ++= Seq("--enable-native-access=ALL-UNNAMED", "-Xmx8g")
Compile / run / fork := true
```

```bash
# 一键构建 / 对拍 / 示例 / 100 句中文压测
./scripts/build.sh
./scripts/run-parity.sh
./scripts/run-example.sh ChatExample /home/muller/models/Qwen3-0.6B 128
./scripts/run-bench.sh    /home/muller/models/Qwen3-0.6B 32 100 1   # 单流
./scripts/run-bench.sh    /home/muller/models/Qwen3-0.6B 32 100 20  # 聚合
```

---

## 五、这件事对 Java 和 Scala 3 意味着什么

过去十年，提到「高性能大模型推理」，默认答案几乎只有 C++ / CUDA / Python 生态：vLLM、TensorRT-LLM、llama.cpp、SGLang。JVM 被贴上了「慢、GC 不可控、碰不了显存」的标签。

inferpeak 想证明的是：**这个标签是历史惯性，不是物理定律。**

### 对 Java 生态的影响

1. **JavaCPP 已经把 JVM 和原生 CUDA 之间的缝隙补上了**。PyTorch 2.16 / CUDA 13.3 / cuDNN 9.25 全部以 Maven 坐标分发，一条 `build.sbt` 就能拉齐整条原生栈，不再需要手工管理 `.so` 路径和 `LD_LIBRARY_PATH` 地狱。
2. **GC 不是原罪，乱分配才是**。只要把热路径改成 Tensor-first、ZERO_COPY 权重、显式 `close()`，热循环里一次 `System.gc()` 都不需要，JVM 同样能跑出带宽受限的极限吞吐。我们把 v1 的 25.50 tok/s 拉到 988.88 tok/s，其中一大半收益来自「按照原生系统的方式管理 JVM 内存」。
3. **企业侧推理不必再开第二套技术栈**。Spark / Flink / Kafka / Spring 的世界里，模型推理终于可以用同一个 JVM、同一套 Maven 依赖、同一个发布流水线落地，同时还能保留一条直通 CUDA Graph 与 INT8 GEMV 的快车道。
4. **Project Panama 的路线被提前验证了**。我们用 `--enable-native-access=ALL-UNNAMED` 运行整套引擎；随着 FFM API 成熟，这条「JVM 编排 + 原生计算」的路径只会更顺滑、更少胶水代码。

### 对 Scala 3 的影响

Scala 3 在这里不是「写起来更短的 Java」，而是承担了系统级建模的责任：

- **代数数据类型与模式匹配**天然适合表达 12 种量化格式、多种 checkpoint 布局、调度器状态机（`submit/plan/commit`）与多模态消息部件；
- **given / extension** 让 `Tensor`、`QuantMatrix`、`PagedKvCache` 的边界转换与类型约束集中在编译期，而不是散落在运行期 `instanceof`；
- **不可变数据结构 + 显式可变热路径**的组合很关键：调度、模板、配置层用不可变值保持正确性，decode 热循环则显式走堆外原生内存，二者边界清晰；
- **它证明了 Scala 3 可以写「引擎」而不只是「服务」**。8,600 行纯 Scala 3 复刻 + 872 行 CUDA 融合 kernel，这不是胶水层的规模，是系统软件的规模。

一句话：**Java 负责生态与部署，Scala 3 负责把复杂系统讲清楚，CUDA 负责把硬件跑到极限。**

---

## 六、为什么说这是一次「堪比美国登月」的尝试

1969 年登月的伟大，不在于「人类第一次把东西送上天」，而在于**在完全没有现成蓝图的情况下，把一级火箭、制导计算机、发动机、生命保障、返回舱整条链路全部自己定义、自己验证、并且带着月岩回来了**。

套壳一个 vLLM，相当于「买了一张现成的飞船票」；而 inferpeak 做的是另一件事：

1. **全栈自定义**：从 safetensors 字节布局、量化矩阵、连续批调度、Paged KV、前缀复用，到单 token 的 INT8 GEMV 与 CUDA Graph，每一层都自己写、自己测。
2. **有对拍、有基准、有反证**：和 HuggingFace 逐 token 一致性核对，和 llama.cpp / splash / TensorRT-LLM / Edge-LLM 同机串行 7 语言 450 条对打，保留**全部原始日志**，包括失败项（GPT4All 全 FAIL、Inferrax 无 `.so`、QVAC 缺库、VL-2B 输出乱码、口径修正记录）。不挑数据、不藏失败。
3. **敢把「阻塞」打穿而不是绕开**：Edge-LLM 的 JavaCPP `calloc` / libstdc++ SSO / `unordered_map` 偏移三连坑，我们直接做二进制补丁修到 167.8 tok/s；无 KV 的 TensorRT-LLM 引擎只有 ~5 tok/s，我们重建 KV 引擎打到 conc=8 1024.20 tok/s。**每一次「不可能」，最后都变成一条可复现的日志。**
4. **带回「月岩」**：真实可用的生成文本、逐 token 对拍结果、450 条多语言压测 CSV、可运行的 Maven 坐标和示例。不是 PPT 上的 TFLOPS，是 100/100 跑完的 `ALL_INFERPEAK_BENCH_PASS`。

当然，登月不是终点。我们现在只是把「JVM + Scala 3 能不能独立造一台推理引擎」这个命题，从「不能」推进到了「已经跑通，而且不慢」。但这一步的意义在于：**它把后来者心里的那堵墙，拆掉了。**

---

## 七、推测：放到 H200 和 B300 上会跑多快？

> **严格声明：以下全部是基于公开硬件规格与 bandwidth-bound 模型的工程推演，未在 H200 / B300 上实测。** 真实数字取决于 kernel 调优、CUDA Graph 覆盖、量化精度路线、调度效率和驱动/HBM 实际达成率。

### 1. 硬件基线对照

| GPU | 显存 | 显存带宽 | BF16 Tensor Core（dense） | 关键特性 |
|---|---:|---:|---:|---|
| **RTX 4060 Laptop**（已实测） | 8 GB GDDR6 | **256 GB/s** | 11.6 TFLOPS | 本 Article 全部实测基线 |
| **H200 SXM** | 141 GB HBM3e | **4.8 TB/s**（18.75×） | 989 TFLOPS | 单卡可常驻大模型 + 超长 KV |
| **B300 / Blackwell Ultra** | 288 GB HBM3e（部分 SKU 270/279 GB） | **8 TB/s**（31.25×） | 2,250 TFLOPS | NVFP4 15 PFLOPS dense，Attention 加速 10.7 TeraExp/s |

### 2. 单流 decode 推算（Qwen3-0.6B，INT8 fused kernel）

LLM decode 是典型的**内存带宽受限**负载：每生成一个 token，都要把权重从 HBM 读一遍。0.6B INT8 权重约 **0.6 GB**，4060 Laptop 的 256 GB/s 理论上约 426 tok/s，我们实测 **274.11 tok/s**（约 64% 有效带宽利用率，含 RoPE/attention/KV 访问与 launch 开销）。

按带宽比例外推，并考虑高端卡上 SM 更多、L2 更大、Graph 覆盖更完整，但 JVM 侧 JNI 与调度开销占比相对下降：

| 场景 | RTX 4060 Laptop（实测） | H200 SXM（推测） | B300（推测） |
|---|---:|---:|---:|
| 0.6B 单流 decode（INT8 fused） | **274 tok/s** | **3,500 – 5,000 tok/s** | **5,500 – 8,000 tok/s** |
| TTFT（短 prompt，融合 prefill） | ~10–15 ms（batch 路径） | 约 1–3 ms | < 1–2 ms |

推演逻辑：4060 实测有效吞吐 × 带宽倍数（18.75× / 31.25×）× 效率修正系数（约 0.7–0.95；H200/B300 的 HBM 效率、L2 命中与更多 SM 会抬升利用率，但 0.6B 模型太小，launch/同步开销会吃掉一部分上限）。

### 3. 批量聚合吞吐推算

batch 越大越平滑权重读取，瓶颈从「权重带宽」逐步转向「算力 + KV 带宽 + 调度」。当前 4060 上 batch=20 聚合 988.88 tok/s；在 H200 / B300 上，141GB / 288GB 显存允许把 batch 直接拉到 **64–256**，同时 `PagedKvCache + PrefixCache + HardwareFit` 可以按显存预算自动规划：

| 场景 | RTX 4060 Laptop（实测） | H200 SXM（推测） | B300（推测） |
|---|---:|---:|---:|
| 0.6B 聚合吞吐（batch 20 → 64/128） | **989 tok/s** @b20 | **15,000 – 30,000 tok/s** | **30,000 – 60,000 tok/s** |
| 70B 级 FP8 / INT4 单卡常驻 | 不可能（8GB） | **可行**（141GB，含长上下文 KV） | **轻松可行**（288GB，高并发长上下文） |
| 300B+ 级模型 | 不可能 | 需多卡张量并行 | **单卡可容纳**（再叠加 NVFP4） |

### 4. 到了 B300，我们还要补的两块拼图

- **NVFP4 / FP8 量化格式接入**：现有 `QuantFormat` 已有 12 种格式，B300 的硬件级 NVFP4（15 PFLOPS dense）需要把两级 block scale（E4M3 微块 + FP32 张量级）写进 `QuantMatrix` 与 fused GEMM，这是吞吐再翻数倍的关键；
- **多卡并行与 Blackwell Attention 加速**：把 `ExpertTierPlanner / HardwareFit` 的显存预算模型扩展到 NVLink 5（1.8 TB/s）多卡域，配合 Blackwell 的指数 attention 加速单元处理超长上下文。

这些不是空想，而是我们已经在 Scala 3 里留好了抽象接口、等着上机验证的下一步。

---

## 八、写在最后

有人问：花这么大力气用 Scala 3 重写一套推理引擎，到底图什么？

图的是**把「能不能」变成「已经跑通」**。

当 JVM 世界也能自己定义调度器、自己管理 KV cache、自己写 INT8 GEMV 与 CUDA Graph，并且在真实 7 语言 450 条压测里和 C++ / CUDA 原生引擎正面掰手腕时，Java 和 Scala 3 的边界就被永久地往外推了一格。

这是一次很笨、很硬、也很浪漫的尝试。就像登月一样——**重要的不是那面旗子，而是你真的把整条链路自己造出来，并且带回了石头。**

---

### 附：开源与复现

- 仓库：<https://github.com/mullerhai/inferpeak>（GitHub 会重定向到 `bytedeco/inferpeak`）
- 中文 README：[`README.zh-CN.md`](../README.zh-CN.md) · 英文 README：[`README.md`](../README.md)
- 压测原始结果：[`results/i18n-bench/RESULTS.md`](../results/i18n-bench/RESULTS.md) · [`results.csv`](../results/i18n-bench/results.csv) · [`charts.png`](../results/i18n-bench/charts.png)
- 性能与口径说明：[`doc/BENCHMARK.md`](BENCHMARK.md) · API：[`doc/API.md`](API.md) · 复刻映射：[`REPLICA_MANIFEST.md`](../REPLICA_MANIFEST.md)
- 一键复现：`./scripts/build.sh && ./scripts/run-parity.sh && ./scripts/run-bench.sh /home/muller/models/Qwen3-0.6B 32 100 1`

> **口径与诚实声明**：文中 988.88 tok/s 为 batch=20 聚合吞吐，单流速度为 274.11 tok/s；Qwen3-VL-2B 文本-only 输出乱码，速度仅代表计算量；H200 / B300 数字为基于公开规格的带宽比例推演，非实测；所有实测日志与失败项均保留在仓库中可查。
