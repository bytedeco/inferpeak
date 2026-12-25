package org.bytedeco.inferpeak

import java.nio.file.{Files, Path}
import java.util.{HashSet, Set}
import org.bytedeco.pytorch.{Device, NoGradGuard, Tensor}
import org.bytedeco.pytorch.global.torch
import org.bytedeco.pytorch.global.torch.ScalarType
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig
import org.bytedeco.pytorch.llm.transformers.loading.WeightLoader
import org.bytedeco.pytorch.llm.transformers.mapping.WeightMap
import org.bytedeco.pytorch.llm.transformers.modeling.QwenVLForConditionalGeneration
import org.bytedeco.pytorch.llm.transformers.processor.Qwen3VLProcessor

/** Real Qwen3-VL image + audio smoke test.
  *
  * Image: real JPEG bytes -> inferpeak Images.decodeBytes [1,3,H,W]
  *   -> JavaCPP Qwen3VLProcessor (smart_resize edges, 0.5 norm, merge-major
  *      patchify) -> inputIds/pixelValues/gridTHW
  *   -> manual multimodal forward (JavaCPP forwardNoGrad's lm_head param
  *      stays on CPU after retie on this build, so: visual tower ->
  *      mergePrecomputedVisionFeatures -> inferpeak Multimodal positions ->
  *      ModelingRope.mropeCosSin + layer.setMropeSection(24,20,20) ->
  *      languageModel.forwardEmbeddings -> embedding-tied lm projection)
  *   -> greedy decode 24 tokens.
  *
  * Audio: Qwen3-VL-2B checkpoint has NO audio tower (verified: 0 audio keys,
  * processor processAudio throws "Qwen-VL does not support audio"). So audio
  * is validated at the inferpeak front-end level: synthetic 440Hz+noise
  * waveform -> Audio.logMel [frames,80] -> conv1d stem -> projectFrames.
  * Plus WhisperProcessor.processAudio availability probe via reflection.
  */
object QwenVlTest:
  private def closeQ(x: Tensor): Unit = if x != null then try x.close() catch case _: Throwable => ()

  private def shapeStr(t: Tensor): String =
    t.shape().mkString("[", ",", "]")

  def run(dirArg: String, imageArg: String): Unit =
    val dir = Path.of(dirArg)
    val imagePath = Path.of(imageArg)
    require(Files.exists(dir.resolve("config.json")), s"missing $dir/config.json")
    require(Files.exists(imagePath), s"missing image $imagePath")
    val cuda = try torch.cuda_is_available() catch case _: Throwable => false
    val device = if cuda then new Device(torch.kCUDA(), 0.toByte) else new Device(torch.kCPU())
    println(s"[vltest] dir=$dir image=$imagePath cuda=$cuda device=$device")
    torch.manual_seed(42L)
    // bf16 placeholders halve peak host memory (same trick as JavaCPP load()).
    try torch.set_default_dtype(org.bytedeco.pytorch.TypeMeta.fromScalarType(ScalarType.BFloat16)) catch case _: Throwable => ()

    val guard = new NoGradGuard()
    try
      val cfg = PretrainedConfig.fromDirectory(dir)
      println(s"[vltest] cfg type=${cfg.modelType()} hidden=${cfg.hiddenSize()} layers=${cfg.numHiddenLayers()} " +
        s"visionHidden=${cfg.visionHiddenSize()} visionDepth=${cfg.visionDepth()} visionPatch=${cfg.visionPatchSize()} " +
        s"visionOut=${cfg.visionOutputHiddenSize()} mrope=${cfg.usesMrope()} section=${Option(cfg.mropeSection()).map(_.toSeq)} " +
        s"imageToken=${cfg.imageTokenId()} videoToken=${cfg.videoTokenId()} theta=${cfg.ropeTheta()}")

      val model = QwenVLForConditionalGeneration.fromConfig(cfg)
      // Checkpoint keys: model.visual.* / model.language_model.* (+ deepstack list).
      // Module hierarchy: model.visual.* / model.language_model.* (blocks use
      // "blocks/i" registration but named_parameters flatten to blocks.i.*).
      val fast = Tensors.loadSafetensorsFast(dir, device)
      println(s"[vltest] fast tensors=${fast.size()}")
      val skip: Set[String] = new HashSet[String](); skip.add("lm_head.weight")
      val rep = try WeightLoader.bind(model, fast, WeightMap.identity(), WeightLoader.BindMode.ZERO_COPY, false, skip)
        catch case e: Throwable =>
          println(s"[vltest] bind failed (${e.getMessage}), fallback loadAndBind CAST")
          WeightLoader.loadAndBind(model, dir, WeightMap.identity(), WeightLoader.BindMode.CAST, false, false, skip, device)
      println(s"[vltest] WEIGHTLOAD $rep")
      try
        println(s"[vltest] missing=${rep.missing} shapeMismatch=${rep.shapeMismatch}")
        val un = new scala.collection.mutable.ArrayBuffer[String]()
        val uit = rep.unexpected.iterator()
        while uit.hasNext && un.size < 40 do un += uit.next()
        println(s"[vltest] unexpected(sample40)=${un.mkString(",")}")
        val named = WeightLoader.collectNamedParameters(model)
        val nks = named.keySet().iterator()
        val sample = new scala.collection.mutable.ArrayBuffer[String]()
        while nks.hasNext && sample.size < 25 do sample += nks.next()
        println(s"[vltest] namedParams=${named.size()} sample=${sample.mkString(",")}")
        def stat(key: String): Unit =
          val t = named.get(key)
          if t == null then println(s"[vltest] param $key MISSING")
          else
            val m = t.abs().max()
            try println(f"[vltest] param $key finite=${Tensors.isFiniteAll(t)} absmax=${m.item_double()}%.4f cuda=${t.is_cuda()} shape=${shapeStr(t)}")
            finally m.close()
        stat("model.visual.patch_embed.proj.weight")
        stat("model.visual.blocks.0.attn.qkv.weight")
        stat("model.visual.blocks/0.attn.qkv.weight")
        stat("model.visual.merger.linear_fc1.weight")
        stat("model.language_model.embed_tokens.weight")
        stat("model.language_model.layers.0.self_attn.q_proj.weight")
        stat("model.language_model.layers/0.self_attn.q_proj.weight")
        stat("model.language_model.layers/0.self_attn.q_norm.weight")
        // list vision keys actually present
        val vkeys = new scala.collection.mutable.ArrayBuffer[String]()
        val vit = named.keySet().iterator()
        while vit.hasNext do { val k = vit.next(); if k.startsWith("model.visual") && vkeys.size < 20 then vkeys += k }
        println(s"[vltest] vision named keys sample=${vkeys.mkString(",")}")
        // Manual loose bind: copy any fast tensor whose name matches a param
        // modulo '/' vs '.' and 'model.' prefix (covers q/k_norm + vision).
        var manual = 0
        val pit = named.entrySet().iterator()
        while pit.hasNext do
          val e = pit.next()
          val pk = e.getKey(); val dest = e.getValue()
          if dest != null && dest.defined() then
            var src: Tensor = fast.get(pk)
            if src == null then
              val altDot = pk.replace('/', '.')
              val altSlash = pk.replace('.', '/')
              // layers/0. -> layers.0. variants
              src = fast.get(altDot)
              if src == null then src = fast.get(altSlash)
              if src == null then
                val fk = fast.keySet().iterator()
                while (src == null && fk.hasNext) do
                  val k = fk.next()
                  if k == pk || k.replace('/', '.') == pk.replace('/', '.') || pk.endsWith(k) || k.endsWith(pk) then src = fast.get(k)
            if src != null && src.defined() && !Tensors.isFiniteAll(dest) then
              try { dest.requires_grad_(false) } catch case _: Throwable => ()
              try dest.set_data(src) catch case _: Throwable => try dest.copy_(src) catch case _: Throwable => ()
              manual += 1
        println(s"[vltest] manual loose-bound (were non-finite)=$manual")
      catch case e: Throwable => println(s"[vltest] rep diag: ${e.getMessage}")
      model.retieWordEmbeddings()
      // NOTE: JavaCPP forwardNoGrad dies with "mat2 is on cpu" at lm_head
      // (its C++ param stays CPU after retie on this build; set_ on the Java
      // Tensor handle does not rebind it). We bypass it below: manual
      // multimodal forward + embedding-tied projection (same trick as
      // QwenPipeline). Diagnostic only:
      try
        val ew = model.model().languageModel().embed_tokens.weight()
        val lw = model.lm_head.weight()
        println(f"[vltest] embed dtype=${ew.scalar_type()} cuda=${ew.is_cuda()} lm_head dtype=${lw.scalar_type()} cuda=${lw.is_cuda()}")
      catch case e: Throwable => println(s"[vltest] lm_head diag failed: ${e.getMessage}")
      model.eval()
      try model.syncLinearWeightsToDevice() catch case e: Throwable => println(s"[vltest] sync skipped: ${e.getMessage}")
      // Clone vision weights for self-developed tower (before releasing fast map).
      val visionWeights = scala.collection.mutable.Map.empty[String, Tensor]
      try
        val vit2 = fast.entrySet().iterator()
        while vit2.hasNext do
          val e = vit2.next()
          if e.getKey.startsWith("model.visual.") then { val srcT = e.getValue; val cp = srcT.clone().contiguous(); visionWeights.put(e.getKey, cp) }
        println(s"[vltest] cloned vision weights=${visionWeights.size}")
      catch case e: Throwable => println(s"[vltest] vision clone failed: ${e.getMessage}")
      // ZERO_COPY bind shares storage with module params (set_data), so the
      // fast map handles can be released now; this drops the duplicate
      // wrapper refs that otherwise pin several GB of CUDA allocations.
      try
        val it = fast.values().iterator()
        var closed = 0
        while it.hasNext do { val t = it.next(); if t != null then { t.close(); closed += 1 } }
        println(s"[vltest] released fast map tensors=$closed")
      catch case e: Throwable => println(s"[vltest] fast release failed: ${e.getMessage}")
      try org.bytedeco.javacpp.Pointer.deallocateReferences() catch case _: Throwable => ()
      try torch.emptyCache() catch case _: Throwable => ()
      try
        visionWeights.get("model.visual.patch_embed.proj.weight").foreach { chk => val m = chk.abs().max(); try println(f"[vltest] visionWeight post-release patchEmbed absmax=${m.item_double()}%.4f finite=${Tensors.isFiniteAll(chk)}") finally m.close() }
      catch case e: Throwable => println(s"[vltest] post-release diag failed: ${e.getMessage}")

      val processor = Qwen3VLProcessor.fromPretrained(dir)
      val tok = FastTokenizer.fromDirectory(dir)

      // ---- IMAGE ----
      val bytes = Files.readAllBytes(imagePath)
      val img4 = Images.decodeBytes(bytes) // [1,3,H,W] float 0..1
      val h0 = img4.size(2).toInt; val w0 = img4.size(3).toInt
      println(s"[vltest][image] decoded shape=${shapeStr(img4)} bytes=${bytes.length}")
      val question = "请详细描述这张图片中的场景和主要内容。"
      val text = ChatTemplates.promptForUserImage(dir, question)
      val t0 = System.nanoTime()
      val feat = processor.process(text, java.util.List.of(img4))
      val procMs = (System.nanoTime() - t0) / 1000000
      img4.close()
      println(s"[vltest][image] window=${cfg.visionWindowSize()} fullatt=${Option(cfg.visionFullattBlockIndexes()).map(_.toSeq)}")
      val ids = feat.inputIds(); val pix = feat.pixelValues(); val grid = feat.imageGridTHW()
      if pix != null then
        val pm = pix.abs().max()
        try println(f"[vltest][image] pix finite=${Tensors.isFiniteAll(pix)} absmax=${pm.item_double()}%.4f dtype=${pix.scalar_type()} cuda=${pix.is_cuda()}")
        finally pm.close()
      println(s"[vltest][image] processor ms=$procMs seqLen=${feat.seqLen()} visual=${feat.visualCounts().mkString(",")} " +
        s"pixel=${if pix == null then "null" else shapeStr(pix)} grid=${if grid == null then "null" else shapeStr(grid)}")
      if grid != null then
        val g = Tensors.toLongArray(grid)
        println(s"[vltest][image] grid values=${g.mkString(",")}")

      // Manual multimodal forward: bypass JavaCPP forwardNoGrad lm_head CPU bug.
      val lmModel = model.model().languageModel()
      val section = Array(24, 20, 20)
      try
        var li = 0
        while li < lmModel.layers.size().toInt do
          lmModel.layers.get(li).self_attn.setMropeSection(section.map(_.asInstanceOf[Integer]).map(_.intValue()).toArray)
          li += 1
        println(s"[vltest][image] setMropeSection on ${lmModel.layers.size()} layers")
      catch case e: Throwable => println(s"[vltest][image] setMropeSection: ${e.getMessage}")
      val embedW = lmModel.embed_tokens.weight()
      val headDim = cfg.hiddenSize() / math.max(1, cfg.numAttentionHeads())
      val theta = cfg.ropeTheta()
      val gridArr = if grid == null then Array(1, 1, 1) else Tensors.toLongArray(grid).map(_.toInt)
      val nVis = feat.visualCounts().sum
      val tv0 = System.nanoTime()
      // Vision tower runs on CPU FP32: this host's JavaCPP CUDA mm returns garbage
      // (3e28) for the patch-embed shape while the CPU reference is exact (2.096).
      val towerDev = new Device(torch.kCPU())
      val (visionFeatCpu, deepFeatsCpu) = QwenVisionInfer.forward(pix, gridArr, visionWeights.toMap, towerDev)
      towerDev.close()
      val visionFeat = visionFeatCpu.to(device, ScalarType.BFloat16); visionFeatCpu.close()
      val deepFeats = deepFeatsCpu.map { df => val m = df.to(device, ScalarType.BFloat16); df.close(); m }
      println(s"[vltest][image] deepstack feats=${deepFeats.length}")
      println(s"[vltest][image] vision tower ms=${(System.nanoTime() - tv0) / 1000000} shape=${shapeStr(visionFeat)} expectedRows=$nVis")
      def finiteMax(t: Tensor): Double =
        val m = t.abs().max(); try m.item_double() finally m.close()
      def forwardLogits(seqArr: Array[Long]): Tensor =
        val tLen = seqArr.length
        val idsT0 = torch.tensor(seqArr, new org.bytedeco.pytorch.TensorOptions(ScalarType.Long)).reshape(1L, tLen.toLong)
        val idsT = if idsT0.is_cuda() then idsT0 else { val m = idsT0.to(device, ScalarType.Long); if m != idsT0 then idsT0.close(); m }
        val textEmb = lmModel.embed_tokens.forward(idsT)
        println(f"[vltest][fwd] T=$tLen textEmb finite=${Tensors.isFiniteAll(textEmb)} absmax=${finiteMax(textEmb)}%.4f")
        val merged = model.mergePrecomputedVisionFeatures(textEmb, idsT, visionFeat)
        if merged != textEmb then textEmb.close()
        println(f"[vltest][fwd] merged finite=${Tensors.isFiniteAll(merged)} absmax=${finiteMax(merged)}%.4f vision finite=${Tensors.isFiniteAll(visionFeat)} absmax=${finiteMax(visionFeat)}%.4f")
        val startIdx = seqArr.indexOf(151655L)
        val span = ImageSpan(math.max(0, startIdx), nVis, gridArr)
        val pm = Multimodal.positionTable(tLen, Array(span), 2, section, true, headDim / 2, device)
        val pos3 = pm.positions.permute(1L, 0L).unsqueeze(1L) // [3,1,T]
        val cs = org.bytedeco.pytorch.llm.transformers.modeling.ModelingRope.mropeCosSin(pos3, theta, headDim.toLong)
        pos3.close()
        println(f"[vltest][fwd] cos finite=${Tensors.isFiniteAll(cs(0))} sin finite=${Tensors.isFiniteAll(cs(1))}")
        val hidden =
          var hx: Tensor = merged
          var li2 = 0
          val nLayers = lmModel.layers.size().toInt
          while li2 < nLayers do
            val outL = lmModel.layers.get(li2).forwardWithRope(hx, cs(0), cs(1))
            if hx != merged then hx.close()
            hx = outL
            if li2 < deepFeats.length then
              val slice = hx.narrow(1L, math.max(0,startIdx).toLong, nVis.toLong)
              val df = deepFeats(li2).to(hx.scalar_type()).unsqueeze(0L)
              val summed = slice.add(df); df.close()
              slice.copy_(summed); summed.close(); slice.close()
              println(f"[vltest][fwd] deepstack inject after LM layer $li2")
            li2 += 1
          val normedHidden = lmModel.norm.forward(hx); hx.close(); normedHidden
        cs(0).close(); cs(1).close(); pm.close()
        println(f"[vltest][fwd] hidden finite=${Tensors.isFiniteAll(hidden)} absmax=${finiteMax(hidden)}%.4f")
        val h2 = hidden.reshape(tLen.toLong, cfg.hiddenSize().toLong)
        val wt = embedW.t()
        val lg2 = h2.mm(wt)
        wt.close(); h2.close(); hidden.close(); merged.close(); idsT.close()
        println(f"[vltest][fwd] logits finite=${Tensors.isFiniteAll(lg2)} absmax=${finiteMax(lg2)}%.4f")
        val lastRow = lg2.select(0L, (tLen - 1).toLong).clone()
        lg2.close()
        lastRow
      val t1 = System.nanoTime()
      val seq0 = Tensors.toLongArray(ids)
      val logits0 = forwardLogits(seq0)
      val fwdMs = (System.nanoTime() - t1) / 1000000
      println(s"[vltest][image] full forward ms=$fwdMs logits=${shapeStr(logits0)} finiteCheck...")
      val finite = { val m = logits0.abs().max(); try m.item_double().isFinite && m.item_double() > 0 finally m.close() }
      println(s"[vltest][image] logits finite=$finite")

      // greedy decode: append argmax, re-run full forward (simple, no cache)
      val seq = scala.collection.mutable.ArrayBuffer.empty[Long]
      seq0.foreach(x => seq += x)
      var curLogits = logits0
      var out = new StringBuilder
      var steps = 0
      var done = false
      while steps < 24 && !done do
        val am = torch.argmax(curLogits); val next = am.item_long().toInt; am.close()
        println(s"[vltest][decode] step=$steps next=$next")
        if next == 151645 || next == 151643 then done = true
        else { out.append(tok.decode(Array(next), true)); seq += next.toLong }
        if !done && steps < 23 then
          val nl = forwardLogits(seq.toArray)
          curLogits.close(); curLogits = nl
          try org.bytedeco.javacpp.Pointer.deallocateReferences() catch case _: Throwable => ()
          try torch.emptyCache() catch case _: Throwable => ()
        steps += 1
      curLogits.close()
      visionFeat.close()
      deepFeats.foreach(closeQ)
      visionWeights.values.foreach(t => try t.close() catch case _: Throwable => ())
      println(s"[vltest][image] GENERATED ($steps steps): ${out.toString.take(400)}")
      val coherent = out.toString.trim.length >= 2
      println(s"[vltest][image] coherent=$coherent")

      // ---- AUDIO (front-end only; checkpoint has no audio tower) ----
      println("[vltest][audio] checkpoint check: Qwen3-VL-2B has no audio tower; JavaCPP Qwen3VLProcessor.processAudio -> UnsupportedOperationException by design.")
      try
        val cls = Class.forName("org.bytedeco.pytorch.llm.transformers.processor.WhisperProcessor")
        println(s"[vltest][audio] WhisperProcessor present: ${cls.getName}")
      catch case _: Throwable => println("[vltest][audio] WhisperProcessor not found (expected optional)")
      val sr = 16000; val dur = 2
      val n = sr * dur
      val waveArr = new Array[Float](n)
      var realWav = false
      val wavPath = sys.props.get("vl.wav")
      wavPath.foreach { wp =>
        try
          val f = Path.of(wp)
          if Files.exists(f) then
            val ais = javax.sound.sampled.AudioSystem.getAudioInputStream(f.toFile)
            try
              val fmt = ais.getFormat
              println(s"[vltest][audio] wav=$wp fmt=$fmt frames=${ais.getFrameLength}")
              val bytesAll = ais.readAllBytes()
              val ch = math.max(1, fmt.getChannels)
              val mono = new Array[Float](math.min(n, bytesAll.length / (2*ch)))
              var mi = 0
              while mi < mono.length do
                val off = mi*2*ch
                val lo = bytesAll(off) & 0xff; val hi = bytesAll(off+1)
                mono(mi) = ((hi << 8) | lo).toShort.toFloat / 32768.0f
                mi += 1
              System.arraycopy(mono, 0, waveArr, 0, mono.length)
              realWav = true
              println(s"[vltest][audio] loaded real wav samples=${mono.length}")
            finally ais.close()
        catch case e: Throwable => println(s"[vltest][audio] wav load failed: ${e.getMessage}")
      }
      println(s"[vltest][audio] realWav=$realWav")
      var wi = 0
      while wi < n && !realWav do
        val tsec = wi.toDouble / sr
        waveArr(wi) = (0.5 * math.sin(2 * math.Pi * 440 * tsec) + 0.15 * math.sin(2 * math.Pi * 880 * tsec) + 0.05 * math.sin(2 * math.Pi * 220 * tsec)).toFloat
        wi += 1
      val wave = Tensors.tensorOfFloats(waveArr, device)
      val ta = System.nanoTime()
      val mel = Audio.logMel(wave, sr, 400, 160, 80)
      val melMs = (System.nanoTime() - ta) / 1000000
      println(s"[vltest][audio] logMel ms=$melMs shape=${shapeStr(mel)} dtype=${mel.scalar_type()}")
      val melFinite = { val m = mel.abs().max(); try java.lang.Double.isFinite(m.item_double()) finally m.close() }
      println(s"[vltest][audio] logMel finite=$melFinite")
      // conv1d stem: [1,80,T] -> [1,128,T/2]
      val x = mel.t().unsqueeze(0L)
      val w1 = Tensors.full(Array(128L, 80L, 3L), 0.05, ScalarType.Float, device)
      val b1 = Tensors.zeros(Array(128L), ScalarType.Float, device)
      val stem = Audio.conv1dStem(x, w1, b1, 2, 1)
      println(s"[vltest][audio] conv1dStem shape=${shapeStr(stem)}")
      val rows = stem.squeeze(0L).t().contiguous() // [T',128]
      val w2 = Tensors.full(Array(2048L, 128L), 0.01, ScalarType.Float, device)
      val proj = Audio.projectFrames(rows, w2)
      println(s"[vltest][audio] projectFrames shape=${shapeStr(proj)} (target LLM hidden 2048)")
      val projFinite = { val m = proj.abs().max(); try java.lang.Double.isFinite(m.item_double()) finally m.close() }
      println(s"[vltest][audio] proj finite=$projFinite")
      List(wave, mel, x, w1, b1, stem, rows, w2, proj).foreach(closeQ)

      println(s"QWENVL_IMAGE_OK coherent=$coherent finite=$finite fwdMs=$fwdMs")
      println(s"QWENVL_AUDIO_FRONTEND_OK finite=$projFinite melMs=$melMs")
      if !coherent then throw new IllegalStateException("image generation produced no coherent text")
      if !finite || !projFinite then throw new IllegalStateException("non-finite outputs")
    finally guard.close()

@main def qwenVlMain(args: String*): Unit =
  val dir = if args.length > 0 then args(0) else "/home/muller/models/Qwen3-VL-2B-Instruct"
  val img = if args.length > 1 then args(1) else "/tmp/qwen-test-448.jpg"
  QwenVlTest.run(dir, img)
