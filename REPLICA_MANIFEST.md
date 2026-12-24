# inferpeak full-replica manifest (vs inferrax-fork Rust @ bindings/java Replica*)

Package: org.bytedeco.inferpeak (no inferrax .so loaded at runtime).

| Rust module | Scala file(s) | Parity coverage |
|---|---|---|
| checkpoint.rs | Checkpoint.scala | open/sharded safetensors, dense+affine+native rows, linear, expert SLRU, eos, summary — verified on real Qwen3-0.6B (311 tensors) |
| decoder.rs | Decoder.scala + Codecs.greedyToken | greedy (lowest-id tie), verify prefix, context-limit resolution, model dispatch kinds |
| dflash2.rs | MistralExpertsDflash.scala (DepthModel/Dflash2) | cpuTopk, observeVerification, DepthModel observe/chooseDepth/state |
| experts.rs | MistralExpertsDflash.scala (Slru) + Checkpoint expert SLRU | two-segment S-LRU insert/touch/touchScan/eviction stats |
| fixture.rs | Fixture.scala | xorshift32 fixture, quantized reference, maxError tolerance |
| generation.rs | Generation.scala + QwenPipeline.scala | SIGINT flags, arg positive/help; generation executed via PyTorch CUDA pipeline |
| lib.rs | Lib.scala | Shape/Weights containers, interrupt flags |
| linear.rs + linear/attention.rs + attention/prefix.rs + prefill.rs + swiglu.rs | Linear.scala + LinearAttention.scala | layoutChecked, stateValidate, swigluCpu, prefillAssignSlots/groupPlan/outerSlabs/capture, deltaLogBytes |
| mistral5.rs | MistralExpertsDflash.scala (Mistral5) | rmsNorm/dot/accumulate/read+writeStreams/activate/route/convolve/decay/gatedNorm/deltaProduct/kvAttend + constants |
| prism.rs | Prism.scala | blockValid, signedHadamard (fwd/inv roundtrip), PrismLoader metadata validation |
| quant.rs | QuantFormat.scala + QuantMatrix.scala + Quant.scala + Codecs.scala | 12 formats, layout, fromF32/fromBf16/fromRawPlanes, dequantize/matmul/sqnr, ActQuantMode, QuantDispatch |
| qwen.rs + qwen/mlp.rs + qwen/resident.rs | Qwen.scala | rmsNorm(offset), convolve, deltaStep, rotate, softmaxVec, splitNext, isLinear, resident sizing, nextRoutes, completeTriples, mlp routing |
| qwen35.rs | Qwen35.scala (+ Qwen.* gated delta) | normOffset convention detection |
| qwen4.rs + qwen4/math.rs + qwen4/prefill.rs | Qwen4.scala | ShortConv planes/push/begin+finishWindow, NGrams create/rows, batch constants |
| scheduler.rs + scheduler/lookahead.rs | Scheduler.scala + Codecs lookahead* | continuous batching submit/plan/commit/cancel, prefix cache LRU, multimodalLcp, trim/select checkpoints, validateOptions, lookahead counters/propose |
| server.rs | Server.scala | totalMemoryBytes, defaultExpertCacheBytes tiers, suffixPrefixOverlap, ServerConfig defaults (HTTP serving itself runs on QwenPipeline in app/Main bench) |
| ui.rs | Ui.scala | visibleLen/truncateAnsi/fitAnsi, clockHms/fmtUptime/fmtBytes/fmtNum, computeTokS, sparklineLevels, termSize, wrap |
| vision.rs | Vision.scala | fnv1a64, decodeBase64, smartResize, mropeAxisBits, ImageSpan/PromptMultimodal build, ImageInput.loadBytes |
| vendor/surgecore (engine/kv/sched) | Surgecore.scala (+ Scheduler.scala) | cdiv, kind/pagesPerShard, zigzag varint put/next, splitmix64 pageKey/chain, record versions, kv pageBytes |

GPU execution note: original Metal kernels (GpuQuantMatrix/QuantEngine upload,
Mistral5/Qwen4/Qwen35 GPU layers, Vision ViT Metal encode, DFlash2 Metal
session) have no JVM/Metal equivalent on this Linux/CUDA host; the pure-Scala
kernels above replicate their math, and end-to-end generation runs on
JavaCPP PyTorch CUDA (Qwen3ForCausalLM, ZERO_COPY safetensors) via QwenPipeline.

## JavaCPP CUDA dependencies (declared in build.sbt)

Version aligned with PyTorch 2.16.0-1.5.14 POM (`cuda 13.3-9.25-1.5.14`):

- `org.bytedeco:cuda:13.3-9.25-1.5.14` (+ `linux-x86_64` classifier) — JavaCPP CUDA presets (cudart/cublas/cudnn/cusolver/cusparse/cupti JNI)
- `org.bytedeco:cuda-platform:13.3-9.25-1.5.14`
- `org.bytedeco:cuda-redist:13.3-9.25-1.5.14` (+ linux-x86_64) — libcudart/libcublas bundle
- `org.bytedeco:cuda-redist-cublas:13.3-9.25-1.5.14` (+ linux-x86_64)
- `org.bytedeco:cuda-redist-cudnn:13.3-9.25-1.5.14` (+ linux-x86_64) — libcudnn.so.9 etc.
- `org.bytedeco:cuda-redist-cusolver:13.3-9.25-1.5.14` (+ linux-x86_64)
- `org.bytedeco:cuda-redist-cusparse:13.3-9.25-1.5.14` (+ linux-x86_64)
- `org.bytedeco:cuda-redist-nccl:13.3-9.25-1.5.14` (+ linux-x86_64)
- `org.bytedeco:cuda-redist-npp:13.3-9.25-1.5.14` (+ linux-x86_64)
- `org.bytedeco:cuda-redist-nvcomp:13.3-9.25-1.5.14` (+ linux-x86_64)

Offline `scripts/build.sh` puts all of the above on `target/cp.txt`;
`scripts/run-bench.sh` derives `LD_LIBRARY_PATH` from the extracted
JavaCPP cache dirs of these jars (cudnn first), so no hand-pinned paths remain.
Verified: `cuda=true`, ZERO_COPY load 311/311, smoke bench PASS.
