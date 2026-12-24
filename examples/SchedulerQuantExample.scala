package org.bytedeco.inferpeak.examples

import org.bytedeco.inferpeak.{QuantFormat, QuantMatrix, Scheduler}

/** Pure-Scala examples: no GPU, no model file needed.
  *
  * Run:
  *   ./scripts/run-example.sh SchedulerQuantExample
  */
@main def SchedulerQuantExample(): Unit =
  // --- Continuous-batching scheduler (submit -> plan -> commit) ---
  val sch = Scheduler.create(151936, List(151645), 4096, 4, 64, 8)
  sch.submit("a", Array(1, 2, 3), 4)
  sch.submit("b", Array(1, 2, 4), 4)
  val feeds = sch.plan()
  println("feeds=" + feeds.map(f => s"${f.id}:${f.toks.length}:${f.emit}").mkString(","))
  val events = sch.commit(Map("a" -> 10, "b" -> 151645))
  println("events=" + events.mkString(", "))
  println("stats=" + sch.statsJson)

  // --- Quantization codec: F32 ->quantized matrix -> dequantize/matmul ---
  for fmt <- QuantFormat.values do
    val cols = math.max(64, fmt.colsAlignment)
    val w = Array.tabulate(cols)(i => 0.01f * (1 + i % 7))
    val m = QuantMatrix.fromF32(fmt, 1, cols, w)
    val y = m.matmul(Array.fill(cols)(0.1f))
    println(f"$fmt%-10s sqnr=${m.sqnr(w)}%7.2f dB out0=${y(0)}%.4f bytes=${m.bytesLen}")
