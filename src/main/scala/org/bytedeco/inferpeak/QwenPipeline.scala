package org.bytedeco.inferpeak

import java.nio.file.Path
import java.util.{ArrayList, HashSet, Set}
import org.bytedeco.pytorch.{Device, NoGradGuard, Tensor}
import org.bytedeco.pytorch.global.torch
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig
import org.bytedeco.pytorch.llm.transformers.loading.WeightLoader
import org.bytedeco.pytorch.llm.transformers.mapping.WeightMap
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM
import ai.huggingface.safetensors.SafeTensors
import io.nativebridge.hfhub.HFClient

object HfHub:
  def ensureLocal(repoId: String, localDir: Path): Path =
    if java.nio.file.Files.exists(localDir.resolve("config.json")) then return localDir
    println(s"[hf-hub] downloading $repoId -> $localDir")
    val client = HFClient.create()
    try
      val model = client.model(repoId.replace('/', ' ').split(" ").headOption.getOrElse("Qwen"),
        repoId.replace('/', ' ').split(" ").lastOption.getOrElse("Qwen3-0.6B"))
      val out = model.snapshotDownload("main", 0L, 0L, localDir.toString, false, false, 4L, 0L)
      println(s"[hf-hub] snapshot -> $out")
      Path.of(out)
    finally client.close()

final class QwenPipeline(val dir: Path) extends AutoCloseable:
  var cfg: PretrainedConfig = null
  var fastTok: FastTokenizer = null
  var nativeTok: org.bytedeco.tokenizers.Tokenizer = null
  var model: Qwen3ForCausalLM = null
  var device: Device = new Device(torch.kCPU())
  var cudaAvailable: Boolean = false
  var fastLoadCount: Int = 0
  // fused native state: initialized lazily ONCE per pipeline (INT8 quantize of
  // all weights is ~hundreds of ms; doing it per prompt destroyed throughput).
  var fusedReady: Boolean = false
  var fusedInitDone: Boolean = false
  var fusedHold: Array[Tensor] = Array.empty
  // Enterprise-hardened JavaCPP DenseKvCache (llm.kvcache): ONE persistent
  // preallocated pool reused across prompts via rewind (no per-prompt alloc,
  // no cat in the hot loop). INFERPEAK_KV=enterprise (opt-in, measured
  // 2026-12-25: 23.6 tok/s heads-geom / 27.2 tok/s kv-geom single-stream on
  // Qwen3-0.6B) | auto (default: fused INT8 first, 271.7 tok/s; enterprise
  // code path retained for A/B). INFERPEAK_KV_GEOM=heads (default) | kv.
  var entKv: DenseKvBridge = null
  var entKvFailed: Boolean = false
  var entKvHeadsGeom: Int = 0

  def open(): Unit =
    cudaAvailable =
      try torch.cuda_is_available()
      catch case _: Throwable => false
    torch.manual_seed(42L)
    if cudaAvailable then device = new Device(torch.kCUDA(), 0.toByte)
    cfg = PretrainedConfig.fromDirectory(dir)
    val tokJson = dir.resolve("tokenizer.json")
    if java.nio.file.Files.exists(tokJson) then
      nativeTok = org.bytedeco.tokenizers.Tokenizer.fromFile(tokJson.toString)
      println(s"[tokenizers] native vocabSize(withAdded)=${nativeTok.getVocabSize(true)}")
    fastTok = FastTokenizer.fromDirectory(dir)
    inspectCheckpoint()
    model = new Qwen3ForCausalLM(cfg)
    val skip: Set[String] = new HashSet[String](); skip.add("lm_head.weight")
    // Qwen3-VL text-only: checkpoint keys model.language_model.* + model.visual.*
    // (no lm_head, tied). Remap language weights onto plain Qwen3 module names
    // and skip vision tower weights entirely (text bench never feeds images).
    var isVlText = false
    try
      val probe = Tensors.fastEntries(dir)
      isVlText = probe.exists(_._1.startsWith("model.language_model."))
      if isVlText then println(s"[qwen-vl] text-only mode: language tensors remapped, visual skipped tensors=${probe.size}")
    catch case _: Throwable => ()
    val fastTensors =
      if isVlText then
        Tensors.loadSafetensorsFast(dir, device,
          k => k.startsWith("model.language_model."),
          k => "model." + k.stripPrefix("model.language_model."))
      else Tensors.loadSafetensorsFast(dir, device)
    fastLoadCount = fastTensors.size()
    val rep =
      try WeightLoader.bind(model, fastTensors, WeightMap.identity(), WeightLoader.BindMode.ZERO_COPY, false, skip)
      catch case _: Throwable => WeightLoader.loadAndBind(model, dir, WeightMap.identity(), WeightLoader.BindMode.ZERO_COPY, true, false, skip, device)
    println(s"[pytorch] WEIGHTLOAD $rep device=$device cuda=$cudaAvailable fastTensors=$fastLoadCount")
    println(f"[cfg] type=${cfg.modelType()} hidden=${cfg.hiddenSize()} layers=${cfg.numHiddenLayers()} heads=${cfg.numAttentionHeads()} kv=${cfg.numKeyValueHeads()} headDim=${cfg.headDim()} theta=${cfg.ropeTheta()}%.0f eps=${cfg.rmsNormEps()} tie=${cfg.tieWordEmbeddings()} vocab=${cfg.vocabSize()} interm=${cfg.intermediateSize()} mrope=${cfg.usesMrope()} section=${Option(cfg.mropeSection()).map(_.toSeq)}")
    try model.retieWordEmbeddings() catch case _: Throwable => ()
    model.eval()

  def inspectCheckpoint(): Unit =
    try
      val ents = Tensors.fastEntries(dir)
      println(s"[safetensors-fast] tensors=${ents.size}")
      for (k,dt,sh,_s,_e) <- ents.take(4) do println(s"[safetensors-fast] $k dtype=$dt shape=${sh.mkString("[", ",", "]")}")
    catch
      case _: Throwable =>
        val st = dir.resolve("model.safetensors")
        if java.nio.file.Files.exists(st) then
          val so = SafeTensors.safeOpen(st)
          try println(s"[safetensors] tensors=${so.keys().size()}") finally so.close()

  def encode(s: String): Array[Int] =
    if nativeTok != null then
      val enc = nativeTok.encode(s, true)
      try enc.getIds()
      finally enc.close()
    else fastTok.encodeToIds(s, true)

  def decode(ids: Array[Int]): String =
    if nativeTok != null then
      try
        val s = nativeTok.decode(ids, ids.length, true)
        if s != null && s.nonEmpty then return s
      catch case _: Throwable => ()
    fastTok.decode(ids, true)

  var lastPromptCount: Int = 0
  var lastGeneratedCount: Int = 0

  private def closeQ(x: Tensor): Unit =
    if x != null then try x.close() catch case _: Throwable => ()

  private def reclaimLight(): Unit =
    try org.bytedeco.javacpp.Pointer.deallocateReferences() catch case _: Throwable => ()

  private def reclaimChunk(): Unit =
    try System.gc() catch case _: Throwable => ()
    reclaimLight()
    try torch.emptyCache() catch case _: Throwable => ()

  private def copySlice(dst: Tensor, dRow: Long, dCol: Long, src: Tensor): Unit =
    val r = dst.narrow(0, dRow, 1L)
    val c = r.narrow(2, dCol, 1L)
    try c.copy_(src) finally { c.close(); r.close() }

  private def flatIds(ids: Array[Long]): Tensor =
    val cpu = torch.tensor(ids, new org.bytedeco.pytorch.TensorOptions(torch.ScalarType.Long))
    val moved = cpu.to(device, torch.ScalarType.Long)
    if moved != cpu then cpu.close()
    moved

  private def argmaxAt(logits: Tensor, b: Int, tt: Int): Int =
    val r1 = logits.select(0L, b.toLong)
    val r2 = r1.select(0L, tt.toLong)
    val am = torch.argmax(r2)
    try am.item_long().toInt finally { am.close(); closeQ(r2); closeQ(r1) }

  // Single argmax kernel over [B,T,V] + single D2H copy (was B syncs/step).
  private def argmaxBatch(logits: Tensor, idxPerRow: Array[Int]): Array[Int] =
    val B = logits.size(0).toInt
    val dimOpt = new org.bytedeco.pytorch.LongOptional(2L)
    val am = try logits.argmax(dimOpt, false) finally dimOpt.close() // [B,T]
    val cpu = am.cpu(); am.close()
    val out = new Array[Int](B)
    var b = 0
    while b < B do
      val r1 = cpu.select(0L, b.toLong)
      val r = r1.select(0L, idxPerRow(b).toLong)
      try out(b) = r.item_long().toInt finally { r.close(); r1.close() }
      b += 1
    cpu.close()
    out

  /** Manual fused batched KV decode. Every temporary explicitly closed;
    * no GC in hot loop. KV buffers store raw kv heads; SDPA enable_gqa. */
  def generateBatch(prompts: Seq[String], maxNew: Int, batchSize: Int = 20): (List[String], List[Int], List[Int]) =
    val allAnswers = scala.collection.mutable.ArrayBuffer.empty[String]
    val allGen = scala.collection.mutable.ArrayBuffer.empty[Int]
    val allPrompt = scala.collection.mutable.ArrayBuffer.empty[Int]
    val eosSet = scala.collection.mutable.Set(151645, 151643)
    if cfg != null then eosSet += cfg.eosTokenId()
    val nLayers = if cfg != null then cfg.numHiddenLayers() else 28
    val nHeads = if cfg != null then cfg.numAttentionHeads() else 16
    val nKv = if cfg != null then cfg.numKeyValueHeads() else 8
    val headDim = if cfg != null then cfg.headDim() else 128
    val hidden = if cfg != null then cfg.hiddenSize() else 1024
    val eps = if cfg != null then cfg.rmsNormEps() else 1e-6
    val theta = if cfg != null then cfg.ropeTheta() else 1e6
    val half = headDim / 2
    val scale = 1.0 / math.sqrt(headDim.toDouble)
    val g = new NoGradGuard()
    val layersList = model.model().layers
    def wt(lin: org.bytedeco.pytorch.nn.modules.LinearImpl): Tensor = lin.weight().t()
    def biasOf(lin: org.bytedeco.pytorch.nn.modules.LinearImpl): Tensor =
      try { val b = lin.bias(); if b != null && b.defined() then b else null }
      catch case _: Throwable => null
    val qWt = Array.tabulate(nLayers)(i => wt(layersList.get(i).self_attn.q_proj))
    val kWt = Array.tabulate(nLayers)(i => wt(layersList.get(i).self_attn.k_proj))
    val vWt = Array.tabulate(nLayers)(i => wt(layersList.get(i).self_attn.v_proj))
    val oWt = Array.tabulate(nLayers)(i => wt(layersList.get(i).self_attn.o_proj))
    val gateWt = Array.tabulate(nLayers)(i => wt(layersList.get(i).mlp.gate_proj))
    val upWt = Array.tabulate(nLayers)(i => wt(layersList.get(i).mlp.up_proj))
    val downWt = Array.tabulate(nLayers)(i => wt(layersList.get(i).mlp.down_proj))
    val qB = Array.tabulate(nLayers)(i => biasOf(layersList.get(i).self_attn.q_proj))
    val kB = Array.tabulate(nLayers)(i => biasOf(layersList.get(i).self_attn.k_proj))
    val vB = Array.tabulate(nLayers)(i => biasOf(layersList.get(i).self_attn.v_proj))
    val oB = Array.tabulate(nLayers)(i => biasOf(layersList.get(i).self_attn.o_proj))
    val gateB = Array.tabulate(nLayers)(i => biasOf(layersList.get(i).mlp.gate_proj))
    val upB = Array.tabulate(nLayers)(i => biasOf(layersList.get(i).mlp.up_proj))
    val downB = Array.tabulate(nLayers)(i => biasOf(layersList.get(i).mlp.down_proj))
    val inNormW = Array.tabulate(nLayers)(i => layersList.get(i).input_layernorm.weight())
    val postNormW = Array.tabulate(nLayers)(i => layersList.get(i).post_attention_layernorm.weight())
    val qNormW = Array.tabulate(nLayers)(i => layersList.get(i).self_attn.q_norm.weight())
    val kNormW = Array.tabulate(nLayers)(i => layersList.get(i).self_attn.k_norm.weight())
    val embedW = model.model().embed_tokens.weight()
    val finalNormW = model.model().norm.weight()
    // lm_head is tied to embeddings on Qwen3/Qwen3-VL (no lm_head.weight in
    // VL checkpoint; the module's lm_head param stays on CPU after retie).
    // Use the (CUDA-resident) embedding matrix directly as lm_head.
    val lmBase0 = if cfg != null && cfg.tieWordEmbeddings() then embedW else model.lmHead().weight()
    val lmBase = if cudaAvailable && !lmBase0.is_cuda() then lmBase0.to(device, lmBase0.scalar_type()) else lmBase0
    if cudaAvailable && !lmBase.is_cuda() then throw new IllegalStateException("lm_head weight not on CUDA after move")
    val lmWt: Tensor = lmBase.t()
    val lmB: Tensor = biasOf(model.lmHead())
    val sampleDt = embedW.scalar_type()

    def rms(x: Tensor, w: Tensor, size: Long): Tensor =
      torch.rms_norm(x, Array(size), new org.bytedeco.pytorch.TensorOptional(w), new org.bytedeco.pytorch.DoubleOptional(eps))
    def lin(x: Tensor, wT: Tensor, bias: Tensor): Tensor =
      val y = torch.mm(x, wT)
      if bias == null then y else { val r = y.add(bias); y.close(); r }

    // cos/sin tables [cap, D]
    val capGlobal = (if prompts.isEmpty then 1 else prompts.map(s => encode(s).length).max) + maxNew + 4
    def buildTable(isCos: Boolean): Tensor =
      val arr = new Array[Float](capGlobal * half)
      var p = 0
      while p < capGlobal do
        var i = 0
        while i < half do
          val ang = p * math.pow(theta, -2.0 * i / headDim)
          arr(p * half + i) = (if isCos then math.cos(ang) else math.sin(ang)).toFloat
          i += 1
        p += 1
      val cpu = torch.tensor(arr, new org.bytedeco.pytorch.TensorOptions(torch.ScalarType.Float))
      val dev1 = cpu.to(device, torch.ScalarType.BFloat16); cpu.close()
      val m = dev1.view(capGlobal.toLong, half.toLong)
      val full = torch.cat(new org.bytedeco.pytorch.TensorVector(m, m), 1L)
      closeQ(m); closeQ(dev1)
      full
    val cosT = buildTable(true)
    val sinT = buildTable(false)

    val kvModeEarly = sys.env.getOrElse("INFERPEAK_KV", "auto").toLowerCase(java.util.Locale.ROOT)
    val entActive = batchSize == 1 && kvModeEarly == "enterprise"
    // ---- fused INT8 single-stream path (inferrax/strata essence: ONE JNI
    // call per token, INT8 GEMV). batchSize==1 only; batched path unchanged.
    // In enterprise-KV mode skip it entirely: its INT8 copies + CUDA graph
    // would co-reside with the DenseKvCache pool and OOM an 8GB card.
    try
      val firstInit = !fusedInitDone
      fusedInitDone = true
      val noBias = qB.forall(_ == null) && kB.forall(_ == null) && vB.forall(_ == null) &&
        oB.forall(_ == null) && gateB.forall(_ == null) && upB.forall(_ == null) && downB.forall(_ == null)
      val dtName = try embedW.scalar_type().toString catch case _: Throwable => ""
      val bf16ok = dtName.contains("BFloat")
      if firstInit && !entActive && cudaAvailable && batchSize == 1 && headDim == 128 && noBias && bf16ok && embedW.is_cuda() && FusedNative.available then
        def cptr(t: Tensor): Long =
          val c = t.contiguous()
          if c != t then fusedHold = fusedHold :+ c
          val pp = c.asInstanceOf[org.bytedeco.pytorch.TensorBase].data_ptr()
          try pp.address() finally pp.close()
        val cap0 = math.max(64, capGlobal)
        val inter = layersList.get(0).mlp.gate_proj.weight().size(0).toInt
        val vocab = embedW.size(0).toInt
        val ptrs = new Array[Long](2 + 11 * nLayers)
        ptrs(0) = cptr(embedW); ptrs(1) = cptr(finalNormW)
        var li3 = 0
        while li3 < nLayers do
          val lay = layersList.get(li3); val base = 2 + li3 * 11
          ptrs(base) = cptr(inNormW(li3)); ptrs(base + 1) = cptr(postNormW(li3))
          ptrs(base + 2) = cptr(qNormW(li3)); ptrs(base + 3) = cptr(kNormW(li3))
          ptrs(base + 4) = cptr(lay.self_attn.q_proj.weight()); ptrs(base + 5) = cptr(lay.self_attn.k_proj.weight())
          ptrs(base + 6) = cptr(lay.self_attn.v_proj.weight()); ptrs(base + 7) = cptr(lay.self_attn.o_proj.weight())
          ptrs(base + 8) = cptr(lay.mlp.gate_proj.weight()); ptrs(base + 9) = cptr(lay.mlp.up_proj.weight())
          ptrs(base + 10) = cptr(lay.mlp.down_proj.weight())
          li3 += 1
        val rc = FusedNative.init(ptrs, nLayers, hidden, inter, nHeads, nKv, headDim, vocab, eps.toFloat, theta, cap0, true)
        fusedReady = rc == 0
        println(s"[fused] nativeInit rc=$rc ready=$fusedReady L=$nLayers H=$hidden I=$inter NH=$nHeads NK=$nKv D=$headDim V=$vocab cap=$cap0 dt=$dtName")
      else if firstInit then println(s"[fused] disabled cuda=$cudaAvailable batch=$batchSize headDim=$headDim noBias=$noBias bf16=$bf16ok")
    catch case t: Throwable => { println(s"[fused] init failed, torch path used: $t"); fusedReady = false }

    def ropeTables(pos: Array[Long], B: Int, T: Int): (Tensor, Tensor) =
      val idxHost = new Array[Long](B * T)
      var b = 0
      while b < B do
        var tt = 0
        while tt < T do { idxHost(b * T + tt) = pos(b) + tt; tt += 1 }
        b += 1
      val idx = flatIds(idxHost)
      val cosSel = cosT.index_select(0, idx)
      val sinSel = sinT.index_select(0, idx)
      idx.close()
      val cosS = cosSel.view(B.toLong, T.toLong, headDim.toLong).unsqueeze(1L)
      val sinS = sinSel.view(B.toLong, T.toLong, headDim.toLong).unsqueeze(1L)
      closeQ(cosSel); closeQ(sinSel)
      (cosS, sinS)

    def applyRope(x: Tensor, cosS: Tensor, sinS: Tensor): Tensor =
      val x1 = x.slice(3L, new org.bytedeco.pytorch.LongOptional(0L), new org.bytedeco.pytorch.LongOptional(half.toLong), 1L)
      val x2 = x.slice(3L, new org.bytedeco.pytorch.LongOptional(half.toLong), new org.bytedeco.pytorch.LongOptional(headDim.toLong), 1L)
      val negx2 = x2.mul(new org.bytedeco.pytorch.Scalar(-1.0))
      val vec = new org.bytedeco.pytorch.TensorVector(negx2, x1)
      val rot = try torch.cat(vec, 3L) finally vec.close()
      val y1 = x.mul(cosS)
      val y2 = rot.mul(sinS)
      val y = y1.add(y2)
      closeQ(y1); closeQ(y2); closeQ(rot); closeQ(negx2); closeQ(x1); closeQ(x2)
      y

    def layerForward(x: Tensor, li: Int, pos: Array[Long], bufK: Tensor, bufV: Tensor, mask: Tensor, prefill: Boolean, cosS: Tensor, sinS: Tensor): Tensor =
      val B = x.size(0).toInt; val T = x.size(1).toInt
      val h = rms(x, inNormW(li), hidden.toLong)
      val h2 = h.view((B * T).toLong, hidden.toLong)
      val q2 = lin(h2, qWt(li), qB(li))
      val k2 = lin(h2, kWt(li), kB(li))
      val v2 = lin(h2, vWt(li), vB(li))
      closeQ(h2); closeQ(h)
      val q3 = q2.view(B.toLong, T.toLong, nHeads.toLong, headDim.toLong)
      val qn = rms(q3, qNormW(li), headDim.toLong); closeQ(q3); closeQ(q2)
      val qT = qn.transpose(1L, 2L); closeQ(qn)
      val k3 = k2.view(B.toLong, T.toLong, nKv.toLong, headDim.toLong)
      val kn = rms(k3, kNormW(li), headDim.toLong); closeQ(k3); closeQ(k2)
      val kT = kn.transpose(1L, 2L); closeQ(kn)
      val v3 = v2.view(B.toLong, T.toLong, nKv.toLong, headDim.toLong)
      val vT = v3.transpose(1L, 2L); closeQ(v3); closeQ(v2)
      val qR = applyRope(qT, cosS, sinS); closeQ(qT)
      val kR = applyRope(kT, cosS, sinS); closeQ(kT)
      // write new KV into buffers
      if prefill then
        val dstK = bufK.narrow(0, 0L, B.toLong); val cK = dstK.narrow(2, 0L, T.toLong); cK.copy_(kR); closeQ(cK); closeQ(dstK)
        val dstV = bufV.narrow(0, 0L, B.toLong); val cV = dstV.narrow(2, 0L, T.toLong); cV.copy_(vT); closeQ(cV); closeQ(dstV)
      else
        var bb = 0
        while bb < B do
          val sk = kR.narrow(0, bb.toLong, 1L); copySlice(bufK, bb.toLong, pos(bb), sk); closeQ(sk)
          val sv = vT.narrow(0, bb.toLong, 1L); copySlice(bufV, bb.toLong, pos(bb), sv); closeQ(sv)
          bb += 1
      val total = (if prefill then T else (pos.max + T).toInt)
      val kView = bufK.narrow(2, 0L, total.toLong)
      val vView = bufV.narrow(2, 0L, total.toLong)
      val scaleOpt = new org.bytedeco.pytorch.DoubleOptional(scale)
      val att =
        if mask != null then torch.scaled_dot_product_attention(qR, kView, vView, new org.bytedeco.pytorch.TensorOptional(mask), 0.0d, false, scaleOpt, true)
        else if prefill then torch.scaled_dot_product_attention(qR, kView, vView, null.asInstanceOf[org.bytedeco.pytorch.TensorOptional], 0.0d, T > 1, scaleOpt, true)
        else torch.scaled_dot_product_attention(qR, kView, vView, null.asInstanceOf[org.bytedeco.pytorch.TensorOptional], 0.0d, false, scaleOpt, true)
      scaleOpt.close(); closeQ(qR); closeQ(kR); closeQ(vT); closeQ(kView); closeQ(vView)
      val attT = att.transpose(1L, 2L)
      val att2 = attT.reshape(B.toLong, T.toLong, (nHeads * headDim).toLong)
      closeQ(attT); closeQ(att)
      val attFlat = att2.view((B * T).toLong, (nHeads * headDim).toLong)
      val o2 = lin(attFlat, oWt(li), oB(li)); closeQ(attFlat); closeQ(att2)
      val o3 = o2.view(B.toLong, T.toLong, hidden.toLong); closeQ(o2)
      val x2 = x.add(o3); closeQ(o3)
      val mh = rms(x2, postNormW(li), hidden.toLong)
      val mh2 = mh.view((B * T).toLong, hidden.toLong)
      val gate = lin(mh2, gateWt(li), gateB(li))
      val up = lin(mh2, upWt(li), upB(li))
      closeQ(mh2); closeQ(mh)
      val sg = torch.silu(gate); closeQ(gate)
      up.mul_(sg); closeQ(sg)
      val down = lin(up, downWt(li), downB(li)); closeQ(up)
      val down3 = down.view(B.toLong, T.toLong, hidden.toLong); closeQ(down)
      val x3 = x2.add(down3); closeQ(x2); closeQ(down3)
      x3

    def embed(ids: Array[Long], B: Int, T: Int): Tensor =
      val idx = flatIds(ids)
      val e = embedW.index_select(0, idx); idx.close()
      val v = e.view(B.toLong, T.toLong, hidden.toLong); closeQ(e); v

    def lmLogits(x: Tensor, B: Int, T: Int): Tensor =
      val hn = rms(x, finalNormW, hidden.toLong)
      val hn2 = hn.view((B * T).toLong, hidden.toLong); closeQ(hn)
      val logits = lin(hn2, lmWt, lmB); closeQ(hn2)
      val V = logits.size(1)
      val l3 = logits.view(B.toLong, T.toLong, V); closeQ(logits); l3

    val kvMode = sys.env.getOrElse("INFERPEAK_KV", "auto").toLowerCase(java.util.Locale.ROOT)
    val kvGeomKv = sys.env.getOrElse("INFERPEAK_KV_GEOM", "heads").equalsIgnoreCase("kv")
    def ensureEntKv(capNeed: Int): DenseKvBridge =
      val geomHeads = if kvGeomKv then nKv else nHeads
      if entKv == null then
        var cap0 = 256
        while cap0 < capNeed do cap0 *= 2
        entKv = new DenseKvBridge(nLayers, geomHeads, headDim, cap0, device, sampleDt)
        entKvHeadsGeom = geomHeads
        // nHeads geometry -> repeatKv path; kv geometry -> native GQA broadcast.
        try model.setKvCacheHeads(geomHeads) catch case _: Throwable => ()
        println(s"[entkv] DenseKvCache pool layers=$nLayers geomHeads=$geomHeads headDim=$headDim cap=$cap0 ${entKv.describe}")
      entKv
    def nextFromHidden(hstate: Tensor, tLast: Int): Int =
      val row = hstate.select(0L, 0L).select(0L, tLast.toLong)
      val r2 = row.reshape(1L, hidden.toLong)
      val lg = torch.mm(r2, lmWt); r2.close(); row.close()
      def argmaxRow(m: Tensor): Int =
        val sel = m.select(0L, 0L); val am = torch.argmax(sel); sel.close()
        try am.item_long().toInt finally am.close()
      if lmB != null then { val lb = lg.add(lmB); lg.close(); try argmaxRow(lb) finally lb.close() }
      else { try argmaxRow(lg) finally lg.close() }
    def enterpriseGen(ids0: Array[Int]): Array[Int] =
      val need = ids0.length + maxNew + 4
      val bridge = ensureEntKv(need)
      bridge.reuseForNext()
      bridge.ensure(need)
      val pastK = bridge.pastK; val pastV = bridge.pastV
      val gen = scala.collection.mutable.ArrayBuffer.empty[Int]
      val idsT = flatIds(ids0.map(_.toLong)).reshape(1L, ids0.length.toLong)
      val emb = model.model().embed_tokens.forward(idsT); idsT.close()
      val r0 = model.model().forwardCached(emb, 0L, pastK, pastV); emb.close()
      if r0.newKs != null then r0.newKs.foreach(closeQ)
      if r0.newVs != null then r0.newVs.foreach(closeQ)
      val hid0 = r0.hiddenOrLogits
      bridge.advanceTo(ids0.length)
      var nxt = nextFromHidden(hid0, ids0.length - 1); hid0.close()
      gen += nxt
      var pos = ids0.length
      while gen.length < maxNew && !eosSet.contains(nxt) do
        val one = flatIds(Array(nxt.toLong)).reshape(1L, 1L)
        val e1 = model.model().embed_tokens.forward(one); one.close()
        val rr = model.model().forwardCached(e1, pos.toLong, pastK, pastV); e1.close()
        if rr.newKs != null then rr.newKs.foreach(closeQ)
        if rr.newVs != null then rr.newVs.foreach(closeQ)
        val hh = rr.hiddenOrLogits
        bridge.advanceTo(pos + 1)
        nxt = nextFromHidden(hh, 0); hh.close()
        gen += nxt; pos += 1
      try System.gc() catch case _: Throwable => ()
      reclaimLight()
      gen.toArray

    try
      var chunkStart = 0
      while chunkStart < prompts.length do
        val chunk = prompts.slice(chunkStart, math.min(prompts.length, chunkStart + batchSize))
        val B = chunk.length
        val ids0 = encode(chunk(0))
        var entDone = false
        if B == 1 && ids0.nonEmpty && kvMode == "enterprise" && !entKvFailed then
          try
            val arrE = enterpriseGen(ids0)
            allGen += arrE.length; allPrompt += ids0.length
            allAnswers += (if arrE.isEmpty then "" else decode(arrE))
            chunkStart += B; entDone = true
          catch
            case t: Throwable =>
              entKvFailed = true
              println(s"[entkv] enterprise KV path failed (${t.getClass.getSimpleName}: ${t.getMessage}), falling back to legacy fused/manual")
        if entDone then ()
        else if fusedReady && B == 1 && ids0.nonEmpty then
          val capN = ids0.length + maxNew + 4
          if FusedNative.resizeKV(capN) != 0 then throw new IllegalStateException("[fused] resizeKV failed")
          var posN = 0
          var curN = ids0(0)
          val genN = scala.collection.mutable.ArrayBuffer.empty[Int]
          var finN = false
          var stepFailN = false
          val firstP = FusedNative.prefill(ids0)
          if firstP >= 0 then
            if maxNew > 0 then
              genN += firstP
              curN = firstP
              posN = ids0.length
              if eosSet.contains(firstP) then finN = true
              while genN.length < maxNew && !finN && !stepFailN do
                val nn2 = FusedNative.step(curN, posN)
                if nn2 < 0 then stepFailN = true
                else
                  genN += nn2
                  curN = nn2
                  posN += 1
                  if eosSet.contains(nn2) then finN = true
          else
            println("[fused] batched prefill failed rc=" + firstP + ", falling back to per-token prefill")
            while posN < ids0.length - 1 && !stepFailN do
              if FusedNative.stepBare(ids0(posN), posN) < 0 then stepFailN = true
              posN += 1
            if !stepFailN && maxNew > 0 then
              val firstN = FusedNative.step(ids0(ids0.length - 1), ids0.length - 1)
              if firstN < 0 then stepFailN = true
              else
                genN += firstN
                curN = firstN
                posN = ids0.length
                if eosSet.contains(firstN) then finN = true
                while genN.length < maxNew && !finN && !stepFailN do
                  val nn2 = FusedNative.step(curN, posN)
                  if nn2 < 0 then stepFailN = true
                  else
                    genN += nn2
                    curN = nn2
                    posN += 1
                    if eosSet.contains(nn2) then finN = true
          if stepFailN then throw new IllegalStateException("[fused] native step failed")
          val arrN = genN.toArray
          if sys.env.get("INFERPEAK_FUSED_DEBUG").isDefined then println(s"[fuseddbg] promptIds=${ids0.take(8).mkString(",")} gen=${arrN.take(16).mkString(",")}")
          allGen += arrN.length; allPrompt += ids0.length
          allAnswers += (if arrN.isEmpty then "" else decode(arrN))
          chunkStart += B
        else
          val promptIdsList = chunk.map(s => encode(s)).toList
          val promptLens = promptIdsList.map(_.length).toArray
          val maxPrompt = if promptLens.isEmpty then 0 else promptLens.max
          val cap = maxPrompt + maxNew + 4
          def newBuf(): Array[Tensor] =
            val opts = new org.bytedeco.pytorch.TensorOptions(sampleDt).device(new org.bytedeco.pytorch.DeviceOptional(device))
            Array.tabulate(nLayers)(_ => torch.zeros(Array[Long](B.toLong, nKv.toLong, cap.toLong, headDim.toLong), opts))
          val bufK = newBuf(); val bufV = newBuf()
          val generated = Array.tabulate(B)(b => scala.collection.mutable.ArrayBuffer.empty[Int])
          val finished = Array.fill(B)(false)
          val current = new Array[Long](B)
          try
            // --- Batched prefill: right-pad prompts, one pass over weights for whole chunk ---
            val cosP = ropeTables(Array.fill(B)(0L), B, maxPrompt)
            // 2D causal+padding mask [B,1,maxP,maxP] float
            val pfMask: Tensor =
              val optsL = new org.bytedeco.pytorch.TensorOptions(torch.ScalarType.Long).device(new org.bytedeco.pytorch.DeviceOptional(device))
              val ar = torch.arange(new org.bytedeco.pytorch.Scalar(maxPrompt.toLong), optsL)
              val col = ar.view(1L, 1L, 1L, maxPrompt.toLong)
              val row = ar.view(1L, 1L, maxPrompt.toLong, 1L)
              val lensT0 = flatIds(promptLens.map(_.toLong))
              val lensT = lensT0.view(B.toLong, 1L, 1L, 1L)
              val causal = col.le(row)
              val inLen = col.lt(lensT)
              val allowed = causal.logical_and(inLen)
              val notAllowed = allowed.logical_not()
              val mopts = new org.bytedeco.pytorch.TensorOptions(sampleDt).device(new org.bytedeco.pytorch.DeviceOptional(device))
              val m = torch.zeros(Array[Long](B.toLong, 1L, maxPrompt.toLong, maxPrompt.toLong), mopts).masked_fill(notAllowed, new org.bytedeco.pytorch.Scalar(-1e9f))
              closeQ(ar); closeQ(col); closeQ(row); closeQ(lensT0); closeQ(lensT); closeQ(causal); closeQ(inLen); closeQ(allowed); closeQ(notAllowed)
              m
            try
              val padHost = new Array[Long](B * maxPrompt)
              var pb = 0
              while pb < B do
                var pt2 = 0
                while pt2 < maxPrompt do
                  padHost(pb * maxPrompt + pt2) = if pt2 < promptLens(pb) then promptIdsList(pb)(pt2).toLong else 151645L
                  pt2 += 1
                pb += 1
              var x = embed(padHost, B, maxPrompt)
              var li = 0
              while li < nLayers do
                val out = layerForward(x, li, Array.fill(B)(0L), bufK(li), bufV(li), pfMask, prefill = true, cosP._1, cosP._2)
                closeQ(x); x = out
                li += 1
              val logits = lmLogits(x, B, maxPrompt); closeQ(x)
              val firsts = argmaxBatch(logits, promptLens.map(_ - 1))
              closeQ(logits)
              var b = 0
              while b < B do
                generated(b) += firsts(b)
                current(b) = firsts(b).toLong
                if eosSet.contains(firsts(b)) then finished(b) = true
                b += 1
            finally
              closeQ(pfMask); closeQ(cosP._1); closeQ(cosP._2)
            var fusedChunkOk = false
            if fusedReady && B == 1 then
              try
                val rrc = FusedNative.resizeKV(cap)
                if rrc == 0 then
                  val kp = new Array[Long](nLayers); val vp = new Array[Long](nLayers)
                  var li2 = 0
                  while li2 < nLayers do
                    val kc = bufK(li2).select(0L, 0L); val vc = bufV(li2).select(0L, 0L)
                    fusedHold = fusedHold ++ Array(kc, vc)
                    kp(li2) = kc.asInstanceOf[org.bytedeco.pytorch.TensorBase].data_ptr().address()
                    vp(li2) = vc.asInstanceOf[org.bytedeco.pytorch.TensorBase].data_ptr().address()
                    li2 += 1
                  fusedChunkOk = FusedNative.importKV(kp, vp, nKv * cap * headDim) == 0
                  if fusedChunkOk then println("[fused] KV imported, native decode engaged")
                  else println("[fused] KV import failed, torch decode used")
              catch case t: Throwable => { println(s"[fused] KV import failed: $t"); fusedChunkOk = false }
            val pastLens = promptLens.clone()
            var step = 1
            if fusedChunkOk then
              while step < maxNew && !finished(0) do
                val nxt = FusedNative.step(current(0).toInt, pastLens(0))
                if nxt < 0 then { println(s"[fused] nativeStep failed rc=$nxt after $step steps"); step = maxNew }
                else
                  generated(0) += nxt
                  if eosSet.contains(nxt) then finished(0) = true
                  current(0) = nxt.toLong
                  pastLens(0) += 1
                  step += 1
            while step < maxNew && !finished.forall(z => z) do
              val totalNow = pastLens.max + 1
              val uniform = pastLens.forall(_ == pastLens(0))
              var mask: Tensor = null
              if !uniform then
                val colOpts = new org.bytedeco.pytorch.TensorOptions(torch.ScalarType.Long).device(new org.bytedeco.pytorch.DeviceOptional(device))
                val col0 = torch.arange(new org.bytedeco.pytorch.Scalar(totalNow.toLong), colOpts)
                val col = col0.view(1L, 1L, 1L, totalNow.toLong); closeQ(col0)
                val plHost = pastLens.map(_.toLong + 1L)
                val plT0 = flatIds(plHost)
                val plT = plT0.view(B.toLong, 1L, 1L, 1L)
                val allowed = col.le(plT)
                val notAllowed = allowed.logical_not()
                val mopts = new org.bytedeco.pytorch.TensorOptions(sampleDt).device(new org.bytedeco.pytorch.DeviceOptional(device))
                mask = torch.zeros(Array[Long](B.toLong, 1L, 1L, totalNow.toLong), mopts).masked_fill(notAllowed, new org.bytedeco.pytorch.Scalar(-1e9f))
                closeQ(col); closeQ(plT0); closeQ(plT); closeQ(allowed); closeQ(notAllowed)
              val cosStep = ropeTables(pastLens.map(_.toLong), B, 1)
              try
                var x = embed(current.clone(), B, 1)
                var li = 0
                while li < nLayers do
                  val out = layerForward(x, li, pastLens.map(_.toLong), bufK(li), bufV(li), mask, prefill = false, cosStep._1, cosStep._2)
                  closeQ(x); x = out
                  li += 1
                val logits = lmLogits(x, B, 1); closeQ(x)
                val nxts = argmaxBatch(logits, Array.fill(B)(0))
                closeQ(logits)
                var bb = 0
                while bb < B do
                  val nxt = nxts(bb)
                  if !finished(bb) then
                    generated(bb) += nxt
                    if eosSet.contains(nxt) then finished(bb) = true
                  current(bb) = if finished(bb) then 151645L else nxt.toLong
                  bb += 1
              finally closeQ(mask); closeQ(cosStep._1); closeQ(cosStep._2)
              var bb = 0
              while bb < B do { pastLens(bb) += 1; bb += 1 }
              step += 1
          finally
            bufK.foreach(closeQ); bufV.foreach(closeQ)
            reclaimChunk()
          var b = 0
          while b < B do
            val ids = generated(b).toArray
            allGen += ids.length; allPrompt += promptLens(b)
            allAnswers += (if ids.isEmpty then "" else decode(ids))
            b += 1
          chunkStart += B
    finally
      closeQ(cosT); closeQ(sinT)
      g.close()
    (allAnswers.toList, allGen.toList, allPrompt.toList)

  def generateText(prompt: String, maxNew: Int): String =
    val t0 = System.nanoTime()
    val (ans, gen, pl) = generateBatch(List(prompt), maxNew, 1)
    lastGeneratedCount = gen.headOption.getOrElse(0)
    lastPromptCount = pl.headOption.getOrElse(0)
    val ms = (System.nanoTime() - t0) / 1000000
    println(s"GEN ms=$ms promptTok=$lastPromptCount outTok=$lastGeneratedCount")
    ans.headOption.getOrElse("")

  def reclaim(): Unit =
    var i = 0
    while i < 2 do { System.gc(); try Thread.sleep(10) catch case _: Throwable => (); i += 1 }
    reclaimLight()
    try torch.emptyCache() catch case _: Throwable => ()

  override def close(): Unit =
    try if entKv != null then { println(s"[entkv] close ${entKv.describe}"); entKv.close(); entKv = null } catch case _: Throwable => ()
    try FusedNative.free() catch case _: Throwable => ()
    try if fastTok != null then fastTok.close() catch case _: Throwable => ()
    try if nativeTok != null then nativeTok.close() catch case _: Throwable => ()
    try if model != null then model.close() catch case _: Throwable => ()
