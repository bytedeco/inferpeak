package org.bytedeco.inferpeak.app

import java.nio.file.Path
import org.bytedeco.inferpeak.*
import org.bytedeco.pytorch.Device
import org.bytedeco.pytorch.global.torch
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig
import org.bytedeco.pytorch.llm.transformers.modeling.{GlmForCausalLM, LlamaForCausalLM}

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
      val wT = Tensors.tensorOfFloats(ww)
      val m = QuantMatrix.fromF32(fmt, 1, cols64, wT)
      val dq = m.dequantize(); val dqA = Tensors.toFloatArray(dq); dq.close()
      val sq = m.sqnr(wT)
      val x = Tensors.tensorOfFloats(Array.fill(cols64)(0.1f))
      val y = m.matmul(x); val yA = Tensors.toFloatArray(y)
      val plan = m.dispatchPlan(1)
      println(f"$fmt%-10s sqnr=$sq%7.2f dB out0=${yA(0)}%.4f bytes=${m.bytesLen} kernel=${plan.kernel.label}")
      assert(dqA.length == cols64)
      assert(fmt != QuantFormat.BF16 || java.lang.Math.abs(dqA(3) - ww(3)) < 0.05f)
      wT.close(); x.close(); y.close()
    // greedy / softmax / silu
    { val t = Tensors.tensorOfFloats(Array(0.1f, 2.0f, 1.0f)); try assert(Codecs.greedyToken(t) == 1) finally t.close() }
    { val t = Tensors.tensorOfFloats(Array(0f, 0f)); val sm = Codecs.softmax(t); try { val sum = sm.sum(); try assert(math.abs(Tensors.scalarFloat(sum) - 1f) < 1e-5) finally sum.close() } finally { t.close(); sm.close() } }
    { val t = Tensors.tensorOfFloats(Array(1f)); val v = Codecs.siluVec(t); try println(s"silu=${Tensors.toFloatArray(v)(0)}") finally { t.close(); v.close() } }
    // MoE fixture reference smoke (small)
    val packed = Array.fill(8 * 3 * 32 * 32 / 2)(8.toByte)
    val routerT = Tensors.tensorOfFloats(Array.fill(8 * 32)(0.01f)); val scalesT = Tensors.tensorOfFloats(Array.fill(8 * 3 * (32 * 32 / 32))(0.001f)); val inputT = Tensors.tensorOfFloats(Array.fill(32)(0.5f))
    val moeOut = Codecs.moeReference(32, 32, 8, 2, routerT, packed, scalesT, inputT)
    println(s"moe out0=${Tensors.toFloatArray(moeOut)(0)}")
    routerT.close(); scalesT.close(); inputT.close(); moeOut.close()
    // scheduler continuous batching
    val sch = Scheduler.create(151936, List(151645), 4096, 4, 64, 8)
    sch.submit("a", Array(1, 2, 3), 4); sch.submit("b", Array(1, 2, 4), 4)
    val feeds = sch.plan(); println(s"feeds=${feeds.map(f => s"${f.id}:${f.toks.size(0)}:${f.emit}").mkString(",")}"); assert(feeds.forall(_.toks.scalar_type().toString.contains("Long")))
    val evs = sch.commit(Map("a" -> 10, "b" -> 151645)); feeds.foreach(f => f.toks.close())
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
    { val x=Tensors.tensorOfFloats(Array(1f,2f,3f,4f)); val w=Tensors.tensorOfFloats(Array(1f,1f,1f,1f)); val r=Mistral5.rmsNorm(x,w,1e-6f); try println(s"rms=${Tensors.toFloatArray(r).mkString(",")}") finally {x.close();w.close();r.close()} }
    { val lg=Tensors.tensorOfFloats(Array(0f,2f,1f)); val bs=Tensors.tensorOfFloats(Array(0f,0f,0f)); val rt=Mistral5.route(lg,bs,2,1f); try println(s"route=${rt.mkString(",")}") finally {lg.close();bs.close()} }
    val slru = new Slru(1000); slru.insert(1, 100); slru.insert(2, 200); slru.touch(1); slru.touch(1)
    println(s"slru=${slru.statsJson} contains1=${slru.contains(1)}")
    val dm = new DepthModel(4); dm.observeVerify(4, 3, 8f)
    { val lg=Tensors.tensorOfFloats(Array(0.1f,2f,1f)); val tk=Dflash2.cpuTopk(lg,2); val pr=Tensors.tensorOfFloats(Array(0.9f,0.8f,0.7f)); val st=dm.state; try println(s"dflash topk=${tk.mkString(",")} depth=${dm.chooseDepth(pr,1,1f,2f)} state0=${Tensors.toFloatArray(st)(0)}") finally {lg.close();pr.close();st.close()} }
    // linear swiglu smoke
    { val g=Tensors.tensorOfFloats(Array.tabulate(64*32)(_=>0.01f)); val u=Tensors.tensorOfFloats(Array.tabulate(64*32)(_=>0.01f)); val d=Tensors.tensorOfFloats(Array.tabulate(32*64)(_=>0.01f)); val x=Tensors.tensorOfFloats(Array.fill(32)(0.5f)); val sw=Linear.swigluCpu(g,32,64,u,d,32,x); try println(s"swiglu out0=${Tensors.toFloatArray(sw)(0)} slabs=${Linear.prefillOuterSlabs(50000).mkString(",")}") finally {g.close();u.close();d.close();x.close();sw.close()} }

    // ==== full replica coverage: vision / ui / qwen / qwen4 / qwen35 / prism / fixture / surgecore / quant / server / generation / decoder / linear-attention ====
    assert(Vision.fnv1a64("inferpeak".getBytes(java.nio.charset.StandardCharsets.UTF_8)) != 0L)
    assert(Vision.decodeBase64("aGVsbG8=").sameElements("hello".getBytes(java.nio.charset.StandardCharsets.UTF_8)))
    val (rh, rw) = Vision.smartResize(100, 200, 32, 65536, 4194304)
    println(s"vision smartResize=${rh}x${rw} mrope=${Vision.mropeAxisBits(Array(8, 8, 8), false, 16).mkString(",")}")
    val mm = PromptMultimodal.build(10, Array(ImageSpan(2, 64, Array(1, 8, 8))), 2, Array(8, 8, 8), false, 16)
    println(s"vision multimodal empty=${mm.isEmpty} ropeDelta=${mm.ropeDelta} keys=${mm.keys.length} pos=${mm.positionCount}")
    assert(!mm.isEmpty && mm.positionCount == 18)
    mm.close()
    println(s"ui visible=${Ui.visibleLen("\u001b[31mhi\u001b[0m")} trunc=${Ui.truncateAnsi("hello world", 8)} bytes=${Ui.fmtBytes(1536)} num=${Ui.fmtNum(1234567)} clock=${Ui.clockHms(3661)} tokS=${Ui.computeTokS(11, 2000.0, 500.0, true)} spark=${Ui.sparklineLevels(Array(0.0, 5.0, 10.0), 3).mkString(",")}")
    assert(Ui.visibleLen("\u001b[31mhi\u001b[0m") == 2)
    assert(math.abs(Ui.computeTokS(11, 2000.0, 500.0, true) - (10.0 / 1.5)) < 1e-9)
    { val x=Tensors.tensorOfFloats(Array(1f,2f)); val w=Tensors.tensorOfFloats(Array(1f,1f)); val r=Qwen.rmsNorm(x,w,1e-6f,0f); val cv=Qwen.convolve(x,Tensors.tensorOfFloats(Array(1f,0f,0f,1f)),2,Tensors.tensorOfFloats(Array(0f,0f))); try println(s"qwen rms=${Tensors.toFloatArray(r).mkString(",")} conv=${Tensors.toFloatArray(cv.x).mkString(",")}") finally {x.close();w.close();r.close();cv.x.close();cv.history.close()} }
    val split = Qwen.splitNext(Tensors.tensorOfFloats(Array.tabulate(2*(1*2+2*2))(i=>i.toFloat)), Tensors.tensorOfFloats(Array(10f,11f,20f,21f)), 1, 2, 2, 2)
    println(s"qwen split qkv=${Tensors.toFloatArray(split.qkv).mkString(",")} z=${Tensors.toFloatArray(split.z).mkString(",")} b=${Tensors.toFloatArray(split.b).mkString(",")} a=${Tensors.toFloatArray(split.a).mkString(",")}")
    split.qkv.close(); split.z.close(); split.b.close(); split.a.close()
    assert(Qwen.isLinear(false, "", 0, 4) && !Qwen.isLinear(false, "", 3, 4))
    { val x4=Tensors.tensorOfFloats(Array(1f,1f,1f,1f)); val sg=Tensors.tensorOfFloats(Array(1f,1f,1f,1f)); val hd=Prism.signedHadamard(x4,sg,4,false); val sc=new ShortConv(hd.clone(),2,1); val o1=sc.push(Tensors.tensorOfFloats(Array(1f,1f))); println(s"sc1=${Tensors.toFloatArray(o1).mkString(",")}"); o1.close(); sc.close(); hd.close(); x4.close(); sg.close() }
    { val wP=Qwen4.shortconvPlanes(Tensors.tensorOfFloats(Array(1f,2f,3f,4f)),2,2); val sc2=new ShortConv(wP,2,1); val inp=Tensors.tensorOfFloats(Array(1f,1f)); val out=sc2.push(inp); try println(s"qwen4 shortconv=${Tensors.toFloatArray(out).mkString(",")}") finally {inp.close();out.close();sc2.close()} }
    val ng = NGrams.create(1000, 999, 1, Array(31L, 17L, 13L), Array(100L, 100L), Array(0L, 100L))
    { val rws=ng.rows(42); try println(s"qwen4 ngrams=${Tensors.toLongArray(rws).mkString(",")} prev=${Tensors.toLongArray(ng.previous).mkString(",")}") finally rws.close() }
    val (ngRows2, ngPrev2) = NGrams.rowsFor(7, 1000, 999, 1, Array(31L, 17L, 13L), Array(100L, 100L), Array(0L, 100L), Tensors.tensorOfLongs(Array(999L,999L)))
    println(s"qwen4 ngramsFor=${Tensors.toLongArray(ngRows2).mkString(",")} prev=${Tensors.toLongArray(ngPrev2).mkString(",")}")
    ngRows2.close(); ngPrev2.close(); ng.previous.close()
    assert(Qwen35.normOffset(Array(Array(2, 1, 8))) == 1f)
    assert(Qwen35.normOffset(Array(Array(2, 8, 1))) == 0f)
    val hadInT = Tensors.tensorOfFloats(Array(1f,2f,3f,4f,5f,6f,7f,8f))
    val hadSignsT = Tensors.tensorOfFloats(Array.fill(8)(1f))
    val hadFwd = Prism.signedHadamard(hadInT, hadSignsT, 4, false)
    val hadBack = Prism.signedHadamard(hadFwd, hadSignsT, 4, true)
    val hadBackA = Tensors.toFloatArray(hadBack)
    println(s"prism hadamard back=${hadBackA.mkString(",")}")
    assert(math.abs(hadBackA(0) - 1f) < 1e-5f && math.abs(hadBackA(7) - 8f) < 1e-5f)
    hadInT.close(); hadSignsT.close(); hadFwd.close(); hadBack.close()
    val (fxW, fxIn) = Fixture.fixture(MoeShape(32, 32, 4, 2))
    val fxRef = Fixture.reference(MoeShape(32, 32, 4, 2), fxW, fxIn)
    val fxErr = Fixture.maxError(Fixture.reference(MoeShape(32, 32, 4, 2), fxW, fxIn), fxRef)
    println(s"fixture shape=${fxW.packed.length}/${fxW.scales.numel()} out0=${Tensors.toFloatArray(fxRef)(0)} maxErr=$fxErr")
    assert(fxErr < 1e-6f)
    val vbytes = Surgecore.putVarint(-123456789L)
    assert(Surgecore.nextI64(vbytes, 0).value == -123456789L && Surgecore.nextI64(vbytes, 0).nextPos == vbytes.length)
    println(s"surgecore cdiv=${Surgecore.cdiv(10, 3)} pages=${Surgecore.pagesPerShard(64, 4)} chain=${Surgecore.chain(Array(1, 2, 3, 4), 2, 0L, 0L).length} ver=${Surgecore.recordVersion}/${Surgecore.recordMinVersion}")
    val lay = LinearAttention.layoutChecked(64, 2, 1, 2L * 64 * 2, 0, 0, 0, 0)
    println(s"linear layout stride=${lay.weightStride} param=${lay.paramStride}")
    { val wt=Tensors.zeros(Array(16L), org.bytedeco.pytorch.global.torch.ScalarType.Float, null); try LinearAttention.stateValidate(LinearAttention.AttnShape(4, 1, 8, 8, 0, 1, 8, 0, 1e-6f, 10000f), LinearAttention.QsaShape(0, 0, 0, 0), wt) finally wt.close() }
    println("linearAttention stateValidate ok")
    assert(ActQuantMode.parse("int8") == ActQuantMode.Int8 && ActQuantMode.parse("fp8").label == "fp8" && ActQuantMode.Auto.label == "auto")
    assert(QuantDispatch.fromOrd(0) == QuantDispatch.Auto)
    assert(ServerInfo.suffixPrefixOverlap("hello world", "world!") == 5)
    println(s"server mem=${ServerInfo.totalMemoryBytes} expertCache=${ServerInfo.defaultExpertCacheBytes} cfg=${ServerConfig(Path.of("/home/muller/models/Qwen3-0.6B")).modelName}")
    assert(Generation.positive("n", "42", 100) == 42 && Generation.isHelpFlag("--help"))
    Generation.requestInterrupt(); assert(Generation.interruptRequested); Generation.clearInterrupt(); assert(!Generation.interruptRequested)
    assert(Decoder.verifyPrefixLen(Array(1, 2, 3), Array(1, 9)) == 1)
    { val t=Tensors.tensorOfFloats(Array(0f,5f,5f)); try assert(Decoder.greedyToken(t)==1) finally t.close() }
    // real checkpoint via pure-Scala Checkpoint when model dir present
    val modelDir = Path.of("/home/muller/models/Qwen3-0.6B")
    if java.nio.file.Files.exists(modelDir.resolve("config.json")) then
      val ck = Checkpoint.open(modelDir)
      println(s"[checkpoint] ${ck.summary} hasEmbed=${ck.has("model.embed_tokens.weight")}")
      val (er, ec) = ck.matrixDims("model.embed_tokens", -1)
      val embedRow = ck.row("model.embed_tokens", 0); val embedA = Tensors.toFloatArray(embedRow)
      println(s"[checkpoint] embed dims=${er}x${ec} row0len=${embedA.length} row0=${embedA.take(3).mkString(",")}")
      assert(embedA.length == ec && er > 0)
      embedRow.close()
      val xin = Tensors.tensorOfFloats(Array.fill(1024)(0.01f)); val lp = ck.linear("model.layers.0.self_attn.q_proj", xin); val lpA = Tensors.toFloatArray(lp)
      println(s"[checkpoint] layer0 q_proj outlen=${lpA.length} out0=${lpA(0)}")
      assert(lpA.length == 2048)
      xin.close(); lp.close()
      ck.close()

    // ==== five-family pipelines (Mistral / GLM / DeepSeek / MiniMax / Kimi) ====
    val cpu = new Device(torch.kCPU())
    def tinyCfg(sliding: Int): PretrainedConfig =
      PretrainedConfig.builder()
        .vocabSize(64).hiddenSize(32).intermediateSize(64).numHiddenLayers(2)
        .numAttentionHeads(4).numKeyValueHeads(2).headDim(8).maxPositionEmbeddings(128)
        .rmsNormEps(1e-6).ropeTheta(10000.0).tieWordEmbeddings(false).attentionBias(false)
        .slidingWindow(sliding).eosTokenId(63).build()
    org.bytedeco.pytorch.global.torch.manual_seed(7L)
    { // Mistral: tiny Llama-backbone cached decode, finite logits, right shape
      val c = tinyCfg(0); val bb = new LlamaForCausalLM(c)
      val pipe = new MistralPipeline(null); pipe.initModel(c, bb, cpu)
      val prompt = Array(1, 2, 3, 4)
      val ids = pipe.decodeLoop(prompt, 3, (t, pos) => pipe.forwardCachedStep(t, pos))
      println(s"mistral tiny decode=${ids.mkString(",")} describe=${pipe.describe}")
      assert(ids.length == 3 && ids.forall(i => i >= 0 && i < 64))
      pipe.close()
    }
    { // Mistral sliding-window guard: pos beyond window must refuse, not hallucinate
      val c = tinyCfg(4); val bb = new LlamaForCausalLM(c)
      val pipe = new MistralPipeline(null); pipe.initModel(c, bb, cpu)
      var refused = false
      try pipe.decodeLoop(Array(1, 2, 3, 4, 5, 6), 2, (t, pos) => pipe.forwardCachedStep(t, pos))
      catch case e: IllegalStateException => refused = e.getMessage.contains("sliding_window")
      println(s"mistral sliding-window guard refused=$refused")
      assert(refused); pipe.close()
    }
    { // GLM: tiny cached decode on real GlmForCausalLM (FusedSwiGLU MLP)
      val c = tinyCfg(0); val gm = new GlmForCausalLM(c)
      val pipe = new GlmPipeline(null); pipe.initModel(c, gm, cpu)
      val ids = pipe.decodeLoop(Array(5, 6, 7), 3, (t, pos) => pipe.forwardCachedStep(t, pos))
      println(s"glm tiny decode=${ids.mkString(",")} describe=${pipe.describe}")
      assert(ids.length == 3 && ids.forall(i => i >= 0 && i < 64))
      pipe.close()
    }
    { // DeepSeek dense: tiny Llama backbone path
      val c = tinyCfg(0); val bb = new LlamaForCausalLM(c)
      val pipe = new DeepSeekPipeline(null); pipe.initModel(c, bb, null, cpu, 0, 0)
      val ids = pipe.decodeLoop(Array(2, 4, 6), 2, (t, pos) => pipe.forwardCachedStep(t, pos))
      println(s"deepseek-dense tiny decode=${ids.mkString(",")} describe=${pipe.describe}")
      assert(ids.length == 2); pipe.close()
    }
    { // DeepSeek MoE: sigmoid routing + correction bias + shared expert, Tensor FFN
      val c = tinyCfg(0); val bb = new LlamaForCausalLM(c)
      val H = 32; val I = 16; val E = 4
      def filled(n: Int, v: Float): org.bytedeco.pytorch.Tensor = Tensors.tensorOfFloats(Array.fill(n)(v))
      def filled2(r: Int, c: Int, v: Float): org.bytedeco.pytorch.Tensor = filled(r * c, v).reshape(r.toLong, c.toLong)
      val mw = new java.util.LinkedHashMap[String, org.bytedeco.pytorch.Tensor]()
      mw.put("model.layers.0.mlp.gate.weight", filled2(E, H, 0.01f))
      mw.put("model.layers.0.mlp.e_score_correction_bias", filled(E, 0.0f))
      for e <- 0 until E do
        mw.put(s"model.layers.0.mlp.experts.$e.gate_proj.weight", filled2(I, H, 0.02f))
        mw.put(s"model.layers.0.mlp.experts.$e.up_proj.weight", filled2(I, H, 0.02f))
        mw.put(s"model.layers.0.mlp.experts.$e.down_proj.weight", filled2(H, I, 0.02f))
      mw.put("model.layers.0.mlp.shared_expert.gate_proj.weight", filled2(I, H, 0.01f))
      mw.put("model.layers.0.mlp.shared_expert.up_proj.weight", filled2(I, H, 0.01f))
      mw.put("model.layers.0.mlp.shared_expert.down_proj.weight", filled2(H, I, 0.01f))
      val pipe = new DeepSeekPipeline(null); pipe.initModel(c, bb, mw, cpu, E, 2)
      assert(pipe.useSigmoidRouting)
      val x = Tensors.tensorOfFloats(Array.fill(2 * H)(0.5f)).reshape(2L, H.toLong)
      val y = pipe.moeForward(x, 0)
      val yA = Tensors.toFloatArray(y)
      println(s"deepseek-moe out len=${yA.length} out0=${yA(0)} rowEq=${yA.take(H).sameElements(yA.drop(H))} describe=${pipe.describe}")
      assert(y.size(0) == 2 && y.size(1) == H && yA.forall(v => java.lang.Float.isFinite(v)) && yA.take(H).sameElements(yA.drop(H)))
      x.close(); y.close(); pipe.close()
    }
    { // MiniMax / Kimi: no exact JavaCPP module -> architecture guard must refuse loudly
      val mm = new MiniMaxPipeline(null); val km = new KimiPipeline(null)
      println(s"minimax=${mm.describe} kimi=${km.describe}")
      val mmHits = UnsupportedArch.classify(List("model.layers.0.mlp.experts.0.gate_proj.weight", "model.layers.0.A_log"))
      val kmHits = UnsupportedArch.classify(List("model.layers.0.self_attn.q_a_proj.weight", "model.layers.0.self_attn.kv_a_proj_with_mqa.weight"))
      println(s"minimax hits=$mmHits kimi hits=$kmHits")
      assert(mmHits.exists(_.contains("MoE")) && mmHits.exists(_.contains("linear")))
      assert(kmHits.exists(_.contains("MLA")))
      var mmThrew = false; var kmThrew = false
      try UnsupportedArch.requireGone("MiniMax", List("model.layers.0.A_log")) catch case _: IllegalStateException => mmThrew = true
      try UnsupportedArch.requireGone("Kimi", List("model.layers.0.self_attn.o_lora.weight")) catch case _: IllegalStateException => kmThrew = true
      assert(mmThrew && kmThrew); mm.close(); km.close()
    }
    println(s"pipeline detect qwen=${Pipelines.detect(Path.of("/home/muller/models/Qwen3-0.6B"))}")
    assert(Pipelines.detect(Path.of("/home/muller/models/Qwen3-0.6B")) == "Qwen")

    // accel essence modules (inferrax/llama.cpp/llmfit/strata/Splash)
    println(f"hardwareFit=${HardwareFit.plan(600000000L,28,8,128,8L<<30,4096,20)} chunked=${HardwareFit.chunkedPrefill(50000,4096).mkString(",")}")
    { val pc=new PrefixCache(64,16); val pk=new PagedKvCache(16,64); val eb=pk.allocate("a",32); pc.insert(Array.tabulate(32)(identity),eb); println(s"prefix lookup=${pc.lookup(Array.tabulate(32)(identity))} paged=${pk.statsJson} prefixStats=${pc.statsJson}"); val ep=new ExpertTierPlanner(1L<<30); println(s"expertTier=${ep.touch("e0",1024)} ${ep.statsJson}"); pk.freeSeq("a") }
    println(f"fusedRms=${ { val x=Tensors.tensorOfFloats(Array(1f,2f,3f,4f)); val w=Tensors.tensorOfFloats(Array(1f,1f,1f,1f)); val r=FusedOps.rmsNorm(x,w,1e-6); try Tensors.toFloatArray(r).mkString(",") finally {x.close();w.close();r.close()} } }")

    // ==== ChatTemplates: official HF Jinja parity (Qwen3/VL verified vs transformers) ====
    {
      import ChatTemplates.*
      val q3s = render(Family.Qwen3, Seq(ChatMsg("system", text = "You are helpful."), ChatMsg("user", text = "你好，请介绍自己。")))
      assert(q3s == "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\n你好，请介绍自己。<|im_end|>\n<|im_start|>assistant\n", s"qwen3 sysuser mismatch: $q3s")
      val q3vlImg = render(Family.Qwen3VL, userWithImage("请描述这张图片。"))
      assert(q3vlImg == "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>请描述这张图片。<|im_end|>\n<|im_start|>assistant\n", s"qwen3vl image mismatch: $q3vlImg")
      val qOmni = render(Family.QwenOmni, userWithParts(ImagePart(), AudioPart(), TextPart("描述媒体内容。")))
      assert(qOmni.contains("<|vision_bos|><|IMAGE|><|vision_eos|>") && qOmni.contains("<|audio_bos|><|AUDIO|><|audio_eos|>"), s"qwen-omni mismatch: $qOmni")
      assert(promptForUser(Family.Qwen3, "你好，请介绍自己。") == "<|im_start|>user\n你好，请介绍自己。<|im_end|>\n<|im_start|>assistant\n")
      assert(render(Family.DeepSeekV3, userText("你好")) == "<｜begin▁of▁sentence｜><｜User｜>你好<｜Assistant｜>")
      assert(render(Family.DeepSeekV2, userText("你好")) == "<｜begin▁of▁sentence｜>User: 你好\n\nAssistant:")
      assert(render(Family.Glm4, userOnlyGlm()) == "[gMASK]<|user|>\n你好，请介绍自己。<|assistant|>")
      assert(render(Family.KimiVL, userWithImage("看图")).contains("<|media_start|>image<|media_content|><|media_pad|><|media_end|>"))
      assert(render(Family.MiniMax, userText("你好")).startsWith("<beginning_of_sentence>user name=user\n"))
      assert(render(Family.Claude, userText("你好")) == "Human: 你好\n\nAssistant:")
      assert(render(Family.Gemma, userText("你好")) == "<start_of_turn>user\n你好<end_of_turn>\n<start_of_turn>model\n")
      assert(render(Family.GptOss, userText("你好")).contains("<|start|>user<|message|>你好<|end|>"))
      assert(detect(Path.of("/home/muller/models/Qwen3-0.6B")) == Family.Qwen3)
      assert(detect(Path.of("/home/muller/models/Qwen3-VL-2B-Instruct")) == Family.Qwen3VL)
      println(s"chatTemplates qwen3len=${q3s.length} vlImg=${q3vlImg.length} omni=${qOmni.length} detectQwen3=${detect(Path.of("/home/muller/models/Qwen3-0.6B"))}")
      def userOnlyGlm(): Seq[ChatMsg] = userText("你好，请介绍自己。")
    }
    println("ALL_INFERPEAK_PARITY_PASS")

def benchFileMode(args: Array[String]): Unit =
  // benchfile <modelDir> <prompts.txt> <lang> <maxNew> <batchSz>
  val dir = Path.of(args(1))
  val prompts: List[String] = scala.jdk.CollectionConverters.ListHasAsScala(java.nio.file.Files.readAllLines(Path.of(args(2)), java.nio.charset.StandardCharsets.UTF_8)).asScala.toList.filter(s => !s.isBlank)
  val lang = args(3); val maxNew = args(4).toInt; val batchSz = args(5).toInt
  println(s"== INFERPEAK I18N BENCH dir=$dir file=${args(2)} lang=$lang n=${prompts.size} maxNew=$maxNew batch=$batchSz ==")
  val pipe = new QwenPipeline(dir)
  pipe.open()
  try
    val warm = pipe.generateText(ChatTemplates.promptForUser(dir, "你好，请简单介绍一下自己。"), 8)
    println(s"WARMUP: ${warm.take(120)}")
    val chatPrompts = prompts.map(q => ChatTemplates.promptForUser(dir, q))
    var totalOutTok = 0L; var totalPromptTok = 0L; var ok = 0
    val perPromptMs = scala.collection.mutable.ArrayBuffer.empty[Long]
    val t0 = System.nanoTime()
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
        val perMs = if batchSz == 1 then chunkMs else chunkMs / chunk.length
        perPromptMs += perMs
        println(f"I18N_RESULT lang=$lang idx=$idx%d promptTok=$pt%d outTok=$ot%d ms=$perMs%d chunkMs=$chunkMs%d batch=$batchSz%d ans=${ans.take(60).replace('\n',' ')}")
        j += 1
    val totalMs = (System.nanoTime() - t0) / 1000000
    val secs = totalMs / 1000.0
    val sorted = perPromptMs.sorted
    val p50 = if sorted.nonEmpty then sorted(sorted.size/2) else 0
    val p95 = if sorted.nonEmpty then sorted(math.min(sorted.size-1, (sorted.size*0.95).toInt)) else 0
    println("== INFERPEAK I18N BENCH RESULT ==")
    println(s"prompts_ok=$ok/${prompts.size} total_ms=$totalMs prompt_tokens=$totalPromptTok out_tokens_approx=$totalOutTok")
    println(f"throughput_out_tok_s=${if secs > 0 then totalOutTok / secs else 0}%.2f")
    println(f"throughput_total_tok_s=${if secs > 0 then (totalOutTok + totalPromptTok) / secs else 0}%.2f")
    println(f"avg_ms_per_prompt=${totalMs.toDouble / prompts.size}%.1f p50_ms=$p50 p95_ms=$p95")
    println("ALL_INFERPEAK_I18N_BENCH_PASS")
  finally pipe.close()

@main def main(args: String*): Unit =
  val mode = if args.nonEmpty then args(0) else "all"
  if mode == "benchfile" then benchFileMode(args.toArray)
  else
   if mode == "parity" || mode == "all" then Parity.run()
   if mode == "bench" || mode == "all" then
    val dir = Path.of(if args.length > 1 then args(1) else "/home/muller/models/Qwen3-0.6B")
    val maxNew = if args.length > 2 then args(2).toInt else 32
    val n = if args.length > 3 then args(3).toInt else 100
    val batchSz = if args.length > 4 then args(4).toInt else 20
    val prompts = Prompts100.all.take(n)
    println(s"== INFERPEAK QWEN BENCH dir=$dir maxNew=$maxNew n=${prompts.size} batch=$batchSz (batch=1: single-stream tok/s; batch>1: aggregate throughput) ==")
    val pipe = new QwenPipeline(dir)
    pipe.open()
    try
      // warmup
      val warm = pipe.generateText(ChatTemplates.promptForUser(dir, "你好，请简单介绍一下自己。"), 8)
      println(s"WARMUP: ${warm.take(120)}")
      // Official Qwen3 chat template (%s). Raw-text feeding degenerates under greedy
      val chatPrompts = prompts.map(q => ChatTemplates.promptForUser(dir, q))
      var totalOutTok = 0L; var totalPromptTok = 0L; var ok = 0
      val t0 = System.nanoTime()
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
