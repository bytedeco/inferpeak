package org.bytedeco.inferpeak.examples

import java.nio.file.Path
import org.bytedeco.inferpeak.QwenPipeline

/** Single-turn chat example (needs a local Qwen3 checkpoint + CUDA).
  *
  * Run:
  *   ./scripts/run-example.sh ChatExample /home/muller/models/Qwen3-0.6B 128
  *
  * The official Qwen3 ChatML template is mandatory: feeding raw text to a
  * chat-trained model under greedy decoding degenerates into repetition
  * (verified token-for-token against HuggingFace transformers). */
@main def ChatExample(args: String*): Unit =
  val dir = Path.of(if args.nonEmpty then args(0) else "/home/muller/models/Qwen3-0.6B")
  val maxNew = if args.length > 1 then args(1).toInt else 128
  val pipe = new QwenPipeline(dir)
  pipe.open()
  try
    val question = "请解释什么是人工智能，用通俗的语言。"
    val chatPrompt = s"<|im_start|>user\n$question<|im_end|>\n<|im_start|>assistant\n"
    val answer = pipe.generateText(chatPrompt, maxNew)
    println(s"Q: $question")
    println(s"A: $answer")
  finally pipe.close()
