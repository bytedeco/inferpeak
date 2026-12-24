# examples 示例

前置：先 `./scripts/build.sh`（脚本会自动构建）；带 GPU 的示例需要本地 Qwen3 检查点与 CUDA。

| 示例 | 命令 | 需要 GPU/模型 | 说明 |
|---|---|---|---|
| SchedulerQuantExample | `./scripts/run-example.sh SchedulerQuantExample` | 否 | Scheduler 提交/规划/提交事件 + 12 种 QuantFormat 量化往返，纯 Scala |
| ChatExample | `./scripts/run-example.sh ChatExample /home/muller/models/Qwen3-0.6B 128` | 是 | 单轮对话；自动套官方 Qwen3 ChatML 模板，128 tokens 可看到完整推理+答案 |
| BatchExample | `./scripts/run-example.sh BatchExample /home/muller/models/Qwen3-0.6B 32` | 是 | 3 条提示 batch=20 同步生成，演示聚合吞吐的来源 |

源码对应：`ChatExample.scala` / `BatchExample.scala` 用 `QwenPipeline.generateText` / `generateBatch`；`SchedulerQuantExample.scala` 用 `Scheduler.create/submit/plan/commit` 与 `QuantMatrix.fromF32/matmul/sqnr`。API 细节见 `../doc/API.md`。
