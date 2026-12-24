# 构建、运行与排错

## 环境要求

| 依赖 | 版本 |
|---|---|
| JDK | GraalVM 25（`~/.jdks/graalvm-jdk-25`，或任意 JDK 21+ 且 `--enable-native-access=ALL-UNNAMED`） |
| Scala | 3.8.4（sbt 项目声明；离线脚本用 SDKMAN scala 3.8.3 的运行时 jar） |
| sbt | 2.0.6（`project/build.properties`） |
| GPU（可选） | CUDA 13.3 兼容显卡；压测机为 RTX 4060 Laptop 8GB |
| 本地 Maven 仓库 | 需预置见下表的全部 `org.bytedeco:*` 构件（含 PyTorch **2.16.0-1.5.14**） |

关键版本陷阱：**PyTorch 必须用 2.16.0-1.5.14**（2.15 有 bug）。Maven 中央仓库最高只有 2.13，2.15/2.16 都是本地构建的。2.16 的 `-linux-x86_64.jar` 与 `-linux-x86_64-gpu.jar` 同时含 `libtorch_cpu.so/libc10.so`，同时上 classpath 会 double-register fallback 而崩溃，所以 `build.sbt`/`scripts/build.sh` 只保留 gpu classifier（超集）。若本地 2.16 主 jar 缺 `Tensor.class` 等根类（残包），需用本地完整构建的 `pytorch.jar` 经 `mvn install:install-file` 重新安装（-DpomFile 指向仓库外临时副本，避免 "cannot install to same path"）。

## 构建（二选一）

```bash
# A) 离线 scalac（最快，已验证）
./scripts/build.sh            # 产物 target/classes + target/cp.txt

# B) sbt（正式构建/发布）
sbt compile
sbt publishLocal              # -> ~/.m2/repository/org/bytedeco/inferpeak/0.1.0-1.5.14/
```

## 运行

```bash
# 纯 Scala 一致性大检查（无需 GPU/模型文件）
./scripts/run-parity.sh       # 期望: ALL_INFERPEAK_PARITY_PASS

# 100 句中文压测（官方 ChatML 模板，batch=20，maxNew=32）
./scripts/run-bench.sh /home/muller/models/Qwen3-0.6B 32 100

# 示例（见 examples/ 与 examples/README.md）
./scripts/run-example.sh SchedulerQuantExample
./scripts/run-example.sh ChatExample  /home/muller/models/Qwen3-0.6B 128
./scripts/run-example.sh BatchExample /home/muller/models/Qwen3-0.6B 32
```

`run-bench.sh` 从 `~/.javacpp/cache` 的 cuda-redist 解压目录拼 `LD_LIBRARY_PATH`（cudnn 优先），并设 `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256`；不要在外部再叠加旧的 `LD_LIBRARY_PATH/LD_PRELOAD`，脚本内部已按 2.16 路径处理。

## 常见错误

| 现象 | 原因/处理 |
|---|---|
| `Tried to register multiple backend fallbacks ... Conjugate` | cpu 与 gpu classifier 同时在 classpath；去掉 cpu 那个（已默认排除） |
| `java.lang.UnsatisfiedLinkError: libtorch_nvshmem.so` | JavaCPP 缓存未解压全；删除 `~/.javacpp/cache/pytorch-2.16.0-1.5.14-linux-x86_64-gpu.jar` 让其重新解压 |
| `value Tensor is not a member of org.bytedeco.pytorch` | 本地 2.16 主 jar 是残包；按上文用完整 jar 经 install-file 重装 |
| 输出复读/答非所问 | 喂了裸文本；必须套官方 ChatML 模板（见 doc/API.md） |
| `CUDA out of memory`（早期版本） | 热循环靠 GC 回收中间张量；现实现已全部显式 `close()`，且不要调大 batch 到显存不足 |
| `a Tensor with 5 elements cannot be converted to Scalar` | `argmaxBatch` 选维层级错误（已修复）；自查 select 的维度数 |

## 目录速览

```text
src/main/scala/org/bytedeco/inferpeak/     引擎本体（QwenPipeline + 各复刻模块）
src/main/scala/org/bytedeco/inferpeak/app/ Main.scala: parity + bench 入口、Prompts100
examples/                                  可运行示例（Chat/Batch/SchedulerQuant）
doc/                                       API.md / BENCHMARK.md / BUILD_AND_RUN.md
scripts/                                   build.sh / run-bench.sh / run-parity.sh / run-example.sh
results/                                   历史压测日志（以 bench-216-100-chat.log 为最终口径）
```
