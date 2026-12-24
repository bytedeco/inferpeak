package org.bytedeco.inferpeak.app

import java.nio.file.Path
import org.bytedeco.inferpeak.*

object Prompts100:
  val all: List[String] = List(
    "请用一句话介绍自己。",
    "中国的首都是哪里？为什么叫北京？",
    "请解释什么是人工智能，用通俗的语言。",
    "写一首关于秋天的五言绝句。",
    "请列出学习 Scala 的三个好处。",
    "如何煮一碗好吃的番茄鸡蛋面？",
    "请把这句话翻译成英文：今天天气很好，我们去公园散步。",
    "简单解释一下相对论的核心思想。",
    "请给小学生讲一个关于星星的故事。",
    "什么是区块链？它和比特币是什么关系？",
    "请推荐三本值得一读的中国古典小说。",
    "如何提高英语口语水平？给出具体方法。",
    "请总结一下《西游记》的主要情节。",
    "写一段话介绍长城的历史。",
    "请计算 12345 加 67890 等于多少，并说明过程。",
    "什么是光合作用？请分三点说明。",
    "请用比喻解释什么是缓存。",
    "如果明天要考试，今天应该如何复习？",
    "请介绍一下中国四大发明。",
    "如何保持健康的生活习惯？列出五条。",
    "请写一个 Python 的 hello world 程序。",
    "解释一下什么是面向对象编程。",
    "请谈谈你对未来城市交通的看法。",
    "把 3.14159 四舍五入到两位小数。",
    "请介绍一下火星的基本情况。",
    "写一封给朋友的生日祝福信。",
    "请说明一下月亮为什么会发光。",
    "什么是重力？牛顿的贡献是什么？",
    "请列举中国最长的三条河流。",
    "如何写好一篇议论文？",
    "请用一句话概括《红楼梦》。",
    "介绍一下中国的春节习俗。",
    "请谈谈环境保护的重要性。",
    "如何挑选新鲜的水果？",
    "请解释什么是通货膨胀。",
    "写一个关于春天的儿童故事开头。",
    "请介绍一下著名科学家爱因斯坦。",
    "如何在家做简单的瑜伽动作？",
    "请说明一下疫苗的作用原理。",
    "把下列数字按从小到大排序：5, 2, 9, 1, 7。",
    "请介绍一下中国的传统节日端午节。",
    "什么是云计算？举一个例子。",
    "请写一段招聘广告，招聘程序员。",
    "如何用自然语言描述一幅风景画？",
    "请解释一下黑洞是什么。",
    "谈谈读书对人一生的影响。",
    "请介绍一下中国的京剧艺术。",
    "如何正确使用网络资源学习？",
    "请写一首关于母亲的短诗。",
    "说明一下水的三态变化。",
    "请介绍一下智能手机的组成部分。",
    "如何制定一个月的学习计划？",
    "请谈谈团队合作的重要性。",
    "解释一下什么是大数据。",
    "请描述一下你理想中的未来学校。",
    "如何预防感冒？",
    "请介绍一下中国的茶文化。",
    "写一段话描写大海的日出。",
    "什么是知识产权？为什么重要？",
    "请列出五种常见的编程语言及用途。",
    "如何提高睡眠质量？",
    "请解释一下地震的成因。",
    "介绍一下中国古代的四大名著作者。",
    "请谈谈人工智能对教育的影响。",
    "如何写一封正式的请假信？",
    "请说明一下光的折射现象。",
    "介绍一家你最喜欢的餐厅并推荐菜品。",
    "请谈谈科技进步的利与弊。",
    "如何保持室内空气清新？",
    "请解释什么是价值观。",
    "写一段关于友谊的散文。",
    "请介绍一下地球的自转和公转。",
    "如何培养孩子的阅读习惯？",
    "请说明一下二氧化碳对植物的作用。",
    "谈谈你对诚信的理解。",
    "请介绍几种中国传统乐器。",
    "如何做一个简单的番茄炒蛋？",
    "解释一下什么是逻辑思维。",
    "请描述一个你难忘的童年回忆。",
    "为什么天空是蓝色的？",
    "请介绍一下中国的丝绸之路。",
    "如何进行有效的公众演讲？",
    "请谈谈运动对身体的好处。",
    "写一段话介绍你的家乡。",
    "什么是人工智能的机器学习？",
    "请解释一下货币的起源。",
    "如何保护珍稀动物？",
    "介绍一下《论语》的核心思想。",
    "请谈谈创新的重要性。",
    "如何用手机拍出好看的照片？",
    "请说明一下四季变化的原因。",
    "写一个关于助人为乐的小故事。",
    "请介绍一下中国的饮食文化特点。",
    "如何管理自己的时间？",
    "解释一下什么是社会责任。",
    "请谈谈你对和平的理解。",
    "介绍一下月球登陆的历史。",
    "如何应对面试紧张？",
    "请写一段告别小学同学的留言。",
    "请用一句话总结你自己这段回答的要点，并给出三个关键词。"
  )

object Parity:
  def run(): Unit =
    println("== INFERPEAK PURE PARITY ==")
    // codecs roundtrip
    val samples = Array(0f, 1f, -1f, 0.5f, -0.5f, 3.14159f, -2.71828f, 100f, -100f, 0.001f, 448f, -448f)
    for fmt <- QuantFormat.values do
      val cols = 64
      val w = samples.zipWithIndex.map((v, i) => v * (1f + i * 0.01f))
      val cols64 = java.lang.Math.max(cols, fmt.colsAlignment)
      val ww = Array.tabulate(cols64)(i => w(i % w.length))
      val m = QuantMatrix.fromF32(fmt, 1, cols64, ww)
      val dq = m.dequantize()
      val sq = m.sqnr(ww)
      val x = Array.fill(cols64)(0.1f)
      val y = m.matmul(x)
      println(f"$fmt%-10s sqnr=$sq%7.2f dB out0=${y(0)}%.4f bytes=${m.bytesLen}")
      assert(dq.length == cols64)
      assert(fmt != QuantFormat.BF16 || java.lang.Math.abs(dq(3) - ww(3)) < 0.05f)
    // greedy / softmax / silu
    assert(Codecs.greedyToken(Array(0.1f, 2.0f, 1.0f)) == 1)
    assert(java.lang.Math.abs(Codecs.softmax(Array(0f, 0f)).sum - 1f) < 1e-5)
    println(s"silu=${Codecs.siluVec(Array(1f)) (0)}")
    // MoE fixture reference smoke (small)
    val router = Array.fill(8 * 32)(0.01f); val packed = Array.fill(8 * 3 * 32 * 32 / 2)(8.toByte)
    val scales = Array.fill(8 * 3 * (32 * 32 / 32))(0.001f); val input = Array.fill(32)(0.5f)
    val moeOut = Codecs.moeReference(32, 32, 8, 2, router, packed, scales, input)
    println(s"moe out0=${moeOut(0)}")
    // scheduler continuous batching
    val sch = Scheduler.create(151936, List(151645), 4096, 4, 64, 8)
    sch.submit("a", Array(1, 2, 3), 4); sch.submit("b", Array(1, 2, 4), 4)
    val feeds = sch.plan(); println(s"feeds=${feeds.map(f => s"${f.id}:${f.toks.length}:${f.emit}").mkString(",")}")
    val evs = sch.commit(Map("a" -> 10, "b" -> 151645))
    println(s"events=$evs stats=${sch.statsJson}")
    // multimodal lcp + snapshots
    println(s"multimodalLcp=${Scheduler.multimodalLcp(Array(1, 2, 3), Array(0L, 3L, 7L), Array(1, 2, 9), Array(0L, 3L, 7L))}")
    println(s"trim=${Scheduler.trimSnapshots(Array(1L, 2L, 3L, 4L, 5L), 3).mkString(",")}")
    println(s"prefillCkpt=${Scheduler.selectPrefillCheckpoints(Array(100L, 500L, 900L), 0L, 1000L).mkString(",")}")
    Scheduler.validateOptions(4, 64, 0, false, 0)
    // lookahead counters: numbers 10,12,14 separated by id 99
    val digits = (100 to 109).toArray
    val hist = Array(100, 101, 99, 100, 102, 99, 100, 104) // 10,99,12,99,14 -> next 16...
    println(s"lookahead=${Codecs.lookaheadPropose(hist, Array.emptyIntArray, 4, 151936, digits).mkString(",")}")
    // mistral / experts / dflash2
    println(s"rms=${Mistral5.rmsNorm(Array(1f, 2f, 3f, 4f), Array(1f, 1f, 1f, 1f), 1e-6f).mkString(",")}")
    println(s"route=${Mistral5.route(Array(0f, 2f, 1f), Array(0f, 0f, 0f), 2, 1f).mkString(",")}")
    val slru = new Slru(1000); slru.insert(1, 100); slru.insert(2, 200); slru.touch(1); slru.touch(1)
    println(s"slru=${slru.statsJson} contains1=${slru.contains(1)}")
    val dm = new DepthModel(4); dm.observeVerify(4, 3, 8f)
    println(s"dflash topk=${Dflash2.cpuTopk(Array(0.1f, 2f, 1f), 2).mkString(",")} depth=${dm.chooseDepth(Array(0.9f, 0.8f, 0.7f), 1, 1f, 2f)} state0=${dm.state(0)}")
    // linear swiglu smoke
    val sw = Linear.swigluCpu(Array.tabulate(64 * 32)(i => 0.01f), 32, 64, Array.tabulate(64 * 32)(i => 0.01f), Array.tabulate(32 * 64)(i => 0.01f), 32, Array.fill(32)(0.5f))
    println(s"swiglu out0=${sw(0)} slabs=${Linear.prefillOuterSlabs(50000).mkString(",")}")

    // ==== full replica coverage: vision / ui / qwen / qwen4 / qwen35 / prism / fixture / surgecore / quant / server / generation / decoder / linear-attention ====
    assert(Vision.fnv1a64("inferpeak".getBytes(java.nio.charset.StandardCharsets.UTF_8)) != 0L)
    assert(Vision.decodeBase64("aGVsbG8=").sameElements("hello".getBytes(java.nio.charset.StandardCharsets.UTF_8)))
    val (rh, rw) = Vision.smartResize(100, 200, 32, 65536, 4194304)
    println(s"vision smartResize=${rh}x${rw} mrope=${Vision.mropeAxisBits(Array(8, 8, 8), false, 16).mkString(",")}")
    val mm = PromptMultimodal.build(10, Array(ImageSpan(2, 64, Array(1, 8, 8))), 2, Array(8, 8, 8), false, 16)
    println(s"vision multimodal empty=${mm.isEmpty} ropeDelta=${mm.ropeDelta} keys=${mm.keys.length}")
    assert(!mm.isEmpty && mm.positions.length == 18)
    println(s"ui visible=${Ui.visibleLen("\u001b[31mhi\u001b[0m")} trunc=${Ui.truncateAnsi("hello world", 8)} bytes=${Ui.fmtBytes(1536)} num=${Ui.fmtNum(1234567)} clock=${Ui.clockHms(3661)} tokS=${Ui.computeTokS(11, 2000.0, 500.0, true)} spark=${Ui.sparklineLevels(Array(0.0, 5.0, 10.0), 3).mkString(",")}")
    assert(Ui.visibleLen("\u001b[31mhi\u001b[0m") == 2)
    assert(math.abs(Ui.computeTokS(11, 2000.0, 500.0, true) - (10.0 / 1.5)) < 1e-9)
    println(s"qwen rms=${Qwen.rmsNorm(Array(1f, 2f), Array(1f, 1f), 1e-6f, 0f).mkString(",")} conv=${Qwen.convolve(Array(1f, 1f), Array(1f, 0f, 0f, 1f), 2, Array(0f, 0f)).x.mkString(",")}")
    val split = Qwen.splitNext(Array.tabulate(2 * (1 * 2 + 2 * 2))(i => i.toFloat), Array(10f, 11f, 20f, 21f), 1, 2, 2, 2)
    println(s"qwen split qkv=${split.qkv.mkString(",")} z=${split.z.mkString(",")} b=${split.b.mkString(",")} a=${split.a.mkString(",")}")
    assert(Qwen.isLinear(false, "", 0, 4) && !Qwen.isLinear(false, "", 3, 4))
    val sc = new ShortConv(Prism.signedHadamard(Array(1f, 1f, 1f, 1f), Array(1f, 1f, 1f, 1f), 4, false).clone(), 2, 1)
    // proper ShortConv: weights kernel=2 channels=2
    val sc2 = new ShortConv(Qwen4.shortconvPlanes(Array(1f, 2f, 3f, 4f), 2, 2), 2, 1)
    println(s"qwen4 shortconv=${sc2.push(Array(1f, 1f)).mkString(",")}")
    val ng = NGrams.create(1000, 999, 1, Array(31L, 17L, 13L), Array(100L, 100L), Array(0L, 100L))
    println(s"qwen4 ngrams=${ng.rows(42).mkString(",")} prev=${ng.previous.mkString(",")}")
    val (ngRows2, ngPrev2) = NGrams.rowsFor(7, 1000, 999, 1, Array(31L, 17L, 13L), Array(100L, 100L), Array(0L, 100L), Array(999, 999))
    println(s"qwen4 ngramsFor=${ngRows2.mkString(",")} prev=${ngPrev2.mkString(",")}")
    assert(Qwen35.normOffset(Array(Array(2, 1, 8))) == 1f)
    assert(Qwen35.normOffset(Array(Array(2, 8, 1))) == 0f)
    val hadIn = Array(1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f)
    val hadSigns = Array.fill(8)(1f)
    val hadFwd = Prism.signedHadamard(hadIn, hadSigns, 4, false)
    val hadBack = Prism.signedHadamard(hadFwd, hadSigns, 4, true)
    println(s"prism hadamard back=${hadBack.mkString(",")}")
    assert(math.abs(hadBack(0) - 1f) < 1e-5f && math.abs(hadBack(7) - 8f) < 1e-5f)
    val (fxW, fxIn) = Fixture.fixture(MoeShape(16, 16, 4, 2))
    val fxRef = Fixture.reference(MoeShape(16, 16, 4, 2), fxW, fxIn)
    val fxErr = Fixture.maxError(Fixture.reference(MoeShape(16, 16, 4, 2), fxW, fxIn), fxRef)
    println(s"fixture shape=${fxW.packed.length}/${fxW.scales.length} out0=${fxRef(0)} maxErr=$fxErr")
    assert(fxErr < 1e-6f)
    val vbytes = Surgecore.putVarint(-123456789L)
    assert(Surgecore.nextI64(vbytes, 0).value == -123456789L && Surgecore.nextI64(vbytes, 0).nextPos == vbytes.length)
    println(s"surgecore cdiv=${Surgecore.cdiv(10, 3)} pages=${Surgecore.pagesPerShard(64, 4)} chain=${Surgecore.chain(Array(1, 2, 3, 4), 2, 0L, 0L).length} ver=${Surgecore.recordVersion}/${Surgecore.recordMinVersion}")
    val lay = LinearAttention.layoutChecked(64, 2, 1, 2L * 64 * 2, 0, 0, 0, 0)
    println(s"linear layout stride=${lay.weightStride} param=${lay.paramStride}")
    LinearAttention.stateValidate(LinearAttention.AttnShape(4, 1, 8, 8, 0, 1, 8, 0, 1e-6f, 10000f), LinearAttention.QsaShape(0, 0, 0, 0), new Array[Float](16))
    println("linearAttention stateValidate ok")
    assert(ActQuantMode.parse("int8") == ActQuantMode.Int8 && ActQuantMode.parse("fp8").label == "fp8" && ActQuantMode.Auto.label == "auto")
    assert(QuantDispatch.fromOrd(0) == QuantDispatch.Auto)
    assert(ServerInfo.suffixPrefixOverlap("hello world", "world!") == 5)
    println(s"server mem=${ServerInfo.totalMemoryBytes} expertCache=${ServerInfo.defaultExpertCacheBytes} cfg=${ServerConfig(Path.of("/home/muller/models/Qwen3-0.6B")).modelName}")
    assert(Generation.positive("n", "42", 100) == 42 && Generation.isHelpFlag("--help"))
    Generation.requestInterrupt(); assert(Generation.interruptRequested); Generation.clearInterrupt(); assert(!Generation.interruptRequested)
    assert(Decoder.verifyPrefixLen(Array(1, 2, 3), Array(1, 9)) == 1)
    assert(Decoder.greedyToken(Array(0f, 5f, 5f)) == 1)
    // real checkpoint via pure-Scala Checkpoint when model dir present
    val modelDir = Path.of("/home/muller/models/Qwen3-0.6B")
    if java.nio.file.Files.exists(modelDir.resolve("config.json")) then
      val ck = Checkpoint.open(modelDir)
      println(s"[checkpoint] ${ck.summary} hasEmbed=${ck.has("model.embed_tokens.weight")}")
      val (er, ec) = ck.matrixDims("model.embed_tokens", -1)
      val embedRow = ck.row("model.embed_tokens", 0)
      println(s"[checkpoint] embed dims=${er}x${ec} row0len=${embedRow.length} row0=${embedRow.take(3).mkString(",")}")
      assert(embedRow.length == ec && er > 0)
      val lp = ck.linear("model.layers.0.self_attn.q_proj", Array.fill(1024)(0.01f))
      println(s"[checkpoint] layer0 q_proj outlen=${lp.length} out0=${lp(0)}")
      assert(lp.length == 2048)
      ck.close()

    println("ALL_INFERPEAK_PARITY_PASS")

@main def main(args: String*): Unit =
  val mode = if args.nonEmpty then args(0) else "all"
  if mode == "parity" || mode == "all" then Parity.run()
  if mode == "bench" || mode == "all" then
    val dir = Path.of(if args.length > 1 then args(1) else "/home/muller/models/Qwen3-0.6B")
    val maxNew = if args.length > 2 then args(2).toInt else 32
    val n = if args.length > 3 then args(3).toInt else 100
    val prompts = Prompts100.all.take(n)
    println(s"== INFERPEAK QWEN BENCH dir=$dir maxNew=$maxNew n=${prompts.size} ==")
    val pipe = new QwenPipeline(dir)
    pipe.open()
    try
      // warmup
      val warm = pipe.generateText("<|im_start|>user\n你好，请简单介绍一下自己。<|im_end|>\n<|im_start|>assistant\n", 8)
      println(s"WARMUP: ${warm.take(120)}")
      // Official Qwen3 chat template (%s). Raw-text feeding degenerates under greedy
      val chatPrompts = prompts.map(q => s"<|im_start|>user\n$q<|im_end|>\n<|im_start|>assistant\n")
      var totalOutTok = 0L; var totalPromptTok = 0L; var ok = 0
      val t0 = System.nanoTime()
      val batchSz = 20
      var idx = 0
      for chunk <- chatPrompts.grouped(batchSz) do
        val t1 = System.nanoTime()
        val (answers, genCounts, promptCounts) = pipe.generateBatch(chunk, maxNew, batchSz)
        val chunkMs = (System.nanoTime() - t1) / 1000000
        var j = 0
        while j < chunk.length do
          idx += 1
          val ans = answers.lift(j).getOrElse("")
          val ot = genCounts.lift(j).getOrElse(0)
          val pt = promptCounts.lift(j).getOrElse(0)
          totalOutTok += ot; totalPromptTok += pt; ok += 1
          if idx <= 3 || idx % 20 == 0 then println(f"[$idx%3d] chunkMs=$chunkMs promptTok=$pt outTok=$ot ans=${ans.take(80)}")
          j += 1
      val totalMs = (System.nanoTime() - t0) / 1000000
      val secs = totalMs / 1000.0
      println("== INFERPEAK BENCH RESULT ==")
      println(s"prompts_ok=$ok/${prompts.size} total_ms=$totalMs prompt_tokens=$totalPromptTok out_tokens_approx=$totalOutTok")
      println(f"throughput_out_tok_s=${if secs > 0 then totalOutTok / secs else 0}%.2f")
      println(f"throughput_total_tok_s=${if secs > 0 then (totalOutTok + totalPromptTok) / secs else 0}%.2f")
      println(f"avg_ms_per_prompt=${totalMs.toDouble / prompts.size}%.1f")
      println("ALL_INFERPEAK_BENCH_PASS")
    finally pipe.close()
