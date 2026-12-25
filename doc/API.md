# inferpeak API 参考

包名：`org.bytedeco.inferpeak`（主包），应用入口 `org.bytedeco.inferpeak.app`，示例包 `org.bytedeco.inferpeak.examples`。

## 1. QwenPipeline（GPU 推理，核心）

```scala
import java.nio.file.Path
import org.bytedeco.inferpeak.QwenPipeline

val pipe = new QwenPipeline(Path.of("/home/muller/models/Qwen3-0.6B"))
pipe.open()                                   // 选 CUDA/CPU、加载 tokenizer、ZERO_COPY 绑定 safetensors 权重(311/311)
val ans: String = pipe.generateText(prompt, maxNew = 128)
pipe.close()
```

| 方法 | 说明 |
|---|---|
| `open()` | `torch.cuda_is_available()` 选设备；nativebridge `tokenizers` + JavaCPP `FastTokenizer`；`WeightLoader.loadAndBind(ZERO_COPY)`；tie embeddings |
| `encode(s): Array[Int]` / `decode(ids): String` | 优先 nativebridge tokenizers，缺失时回退 FastTokenizer |
| `generateText(prompt, maxNew): String` | 单条生成；同时更新 `lastPromptCount` / `lastGeneratedCount` |
| `generateBatch(prompts, maxNew, batchSize=20): (answers, genCounts, promptCounts)` | 批量增量 KV decode：右填充 batched prefill（causal+padding mask，`enable_gqa` SDPA）后单 token 步进；每行独立 KV/len/EOS，finished 行填 pad id 151645 |
| `inspectCheckpoint()` | 用 safetensors 列出张量数与前 4 个张量的 dtype/shape |
| `close()` | 释放 tokenizer 与模型 |

热路径要点：prefill 只算一次并写满 KV 缓冲区 `[B, nKv, cap, headDim]`；decode 每步只算 1 个 token；RoPE cos/sin 表每步只构建一次供 28 层复用；argmax 每步只做 1 次 GPU kernel + 1 次 D2H 拷贝；每个临时 `Tensor` 显式 `close()`，热循环内不做 `System.gc()`。EOS 默认 `{151645, 151643} ∪ {cfg.eosTokenId}`。

官方 chat/prompt 模板统一走 `ChatTemplates`（喂裸文本会在贪心下复读，已与 HF transformers Jinja 逐字节对拍）：
Qwen3/Qwen4、Qwen3-VL、Qwen2.5-Omni、DeepSeek-V2/V3、GLM-4/GLM-4-MoE(GLM-4.5)、Kimi/Kimi-VL、MiniMax、MiMo/MiMo-VL、Claude、Gemini/Gemma、GPT-OSS/Harmony。

```scala
import org.bytedeco.inferpeak.ChatTemplates
val prompt = ChatTemplates.promptForUser(dir, question)          // 按目录自动检测家族
val imgPrompt = ChatTemplates.promptForUserImage(dir, caption)   // 图/音/视频占位符按家族展开
val any = ChatTemplates.render(ChatTemplates.familyForAlias("gpt-oss"), msgs)
```

多模态消息用 `ChatTemplates.userWithImage/Video/Audio(caption)` 或
`userWithParts(ImagePart(), AudioPart(), TextPart(...))` 构造 `ChatMsg`。

## 2. Checkpoint（纯 Scala 读 safetensors）

```scala
import org.bytedeco.inferpeak.Checkpoint
val ck = Checkpoint.open(Path.of("/home/muller/models/Qwen3-0.6B"))
ck.summary                  // 架构/层数等摘要
ck.has("model.embed_tokens.weight")
val (rows, cols) = ck.matrixDims("model.embed_tokens", -1)
val row0 = ck.row("model.embed_tokens", 0)          // 反量化行
val out  = ck.linear("model.layers.0.self_attn.q_proj", Array.fill(1024)(0.01f))
ck.close()
```

同时提供 `tensorNames`、`tensorsJson`、`configJson`、`shape(name)`、`isEos(t)`、expert S-LRU 访存等。

## 3. Scheduler（连续批处理调度）

```scala
import org.bytedeco.inferpeak.Scheduler
val sch = Scheduler.create(vocab = 151936, stop = List(151645), ctx = 4096, maxSeq = 4, budget = 64, cap = 8)
sch.submit("a", Array(1, 2, 3), /*maxNew*/ 4)
val feeds = sch.plan()                       // List[Feed(id, toks, emit)]
val events = sch.commit(Map("a" -> 10, "b" -> 151645))
sch.statsJson                                // 前缀缓存 hits/misses 等
```

另含 `multimodalLcp`、`trimSnapshots`、`selectPrefillCheckpoints`、`validateOptions`、`setPrefixCapacity`、`cancel`、`clearPrefix`。

## 4. Quant / Codecs

- `QuantFormat`：12 种格式枚举（ordinal/wireName/bitsPerWeight/nominalBits/colsAlignment/hasNativeNax），`fromOrd` / `parse`。
- `QuantMatrix.fromF32(fmt, rows, cols, w)` / `fromBf16` / `fromRawPlanes`；`dequantize()`、`matmul(x)`、`sqnr(ref)`、`bytesLen`。
- `Codecs`：greedy/softmax/silu、BF16↔F32、MoE 参考实现、lookahead 计数器。

## 5. 其余复刻模块（纯 Scala，无 GPU）

`Qwen` / `Qwen35` / `Qwen4`（rmsNorm、convolve、ShortConv、NGrams）、`Linear` / `LinearAttention`（swiglu、prefill slabs、layoutChecked）、`Prism`（signedHadamard 正逆变换）、`Mistral5` / `Dflash2` / `DepthModel` / `Slru`（experts）、`Vision`（fnv1a64、smartResize、mrope）、`Ui`、`Server`、`Generation`、`Decoder`、`Fixture`、`Surgecore`。完整映射见仓库根目录 `REPLICA_MANIFEST.md`。

## 6. HfHub

`HfHub.ensureLocal(repoId, localDir)`：本地已有 `config.json` 直接返回，否则经 hf-hub 原生库下载快照。


## Tensor-first + Accel（2026-12-25）

默认数据类型为 `org.bytedeco.pytorch.Tensor`。入口：`Tensors.loadSafetensorsFast`（FastSafeLoader, copyOut=false）、`Tensors.tensorOfFloats/Longs/Bytes`（仅边界）、`Tensors.toFloatArray/toLongArray/toByteArray`（仅边界回收）。加速模块见 `Accel.scala`：`FusedOps.rmsNorm/swigluMLP/qkNormRope/greedyNext`、`PagedKvCache`、`PrefixCache`、`ExpertTierPlanner`、`HardwareFit.plan/chunkedPrefill`；量化分发见 `QuantMatrix.dispatchPlan(batch)`（batch=1 → GEMV, prefill → GEMM）。
