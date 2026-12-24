package org.bytedeco.inferpeak.examples

import java.nio.file.Path
import org.bytedeco.inferpeak.QwenPipeline

/** Continuous-batch example: N prompts share every weight read.
  *
  * A 0.6B BF16 model is ~1.2 GB of weights per token step;  batching 20
  * prompts amortizes that read over 20 tokens, which is how the 100-prompt
  * benchmark reaches ~943 tok/s aggregate on an RTX 4060 Laptop.
  *
  * Run:
  *   ./scripts/run-example.sh BatchExample /home/muller/models/Qwen3-0.6B 32
  */
@main def BatchExample(args: String*): Unit =
  val dir = Path.of(if args.nonEmpty then args(0) else "/home/muller/models/Qwen3-0.6B")
  val maxNew = if args.length > 1 then args(1).toInt else 32
  val questions = List(
    "请用一句话介绍自己。",
    "中国的首都是哪里？为什么叫北京？",
    "为什么天空是蓝色的？")
  val chatPrompts = questions.map(q => s"<|im_start|>user\n$q<|im_end|>\n<|im_start|>assistant\n")
  val pipe = new QwenPipeline(dir)
  pipe.open()
  try
    val (answers, genCounts, promptCounts) = pipe.generateBatch(chatPrompts, maxNew, batchSize = 20)
    questions.indices.foreach { i =>
      println(f"[${i + 1}] promptTok=${promptCounts(i)} outTok=${genCounts(i)}")
      println(answers(i))
      println("---")
    }
  finally pipe.close()
