package org.bytedeco.inferpeak

import java.nio.file.Path
import java.util.{HashSet, Set}
import org.bytedeco.pytorch.{Device, NoGradGuard, Scalar, ScalarTypeOptional, Tensor, TensorOptions}
import org.bytedeco.pytorch.global.torch
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig
import org.bytedeco.pytorch.llm.transformers.loading.WeightLoader
import org.bytedeco.pytorch.llm.transformers.mapping.WeightMap
import org.bytedeco.pytorch.llm.transformers.modeling._

/** Common contract for every model-family pipeline (Qwen/Mistral/GLM/
  * DeepSeek/MiniMax/Kimi). Mirrors QwenPipeline's surface so `app.Main`
  * bench can drive any family through one interface. */
trait TextPipeline extends AutoCloseable:
  def family: String
  def open(): Unit
  def encode(s: String): Array[Int]
  def decode(ids: Array[Int]): String
  def generateText(prompt: String, maxNew: Int): String
  def generateBatch(prompts: Seq[String], maxNew: Int, batchSize: Int = 20): (List[String], List[Int], List[Int]) =
    val ans = scala.collection.mutable.ArrayBuffer.empty[String]
    val gen = scala.collection.mutable.ArrayBuffer.empty[Int]
    val prm = scala.collection.mutable.ArrayBuffer.empty[Int]
    for p <- prompts do
      val ids = encode(p); prm += ids.length
      val out = generateText(p, maxNew)
      ans += out; gen += encode(out).length
    (ans.toList, gen.toList, prm.toList)
  def describe: String

/** Shared tokenizer/device/KV plumbing. `dir == null` is the parity-test
  * mode: tokenizer skipped, caller injects a tiny module via initModel. */
abstract class BasePipeline(var dir: Path) extends TextPipeline:
  var cfg: PretrainedConfig = null
  var fastTok: FastTokenizer = null
  var nativeTok: org.bytedeco.tokenizers.Tokenizer = null
  var device: Device = new Device(torch.kCPU())
  var cudaAvailable = false
  /** JavaCPP DenseKvCache bridge: preallocated in-place buffers (see KvCacheTensor).
    * Not batched QwenPipeline buffers — single-sequence cached decode only. */
  var kvBridge: DenseKvBridge = null
  def kvK: Array[Tensor] = if kvBridge == null then Array.empty else kvBridge.pastK
  def kvV: Array[Tensor] = if kvBridge == null then Array.empty else kvBridge.pastV
  def kvCap: Int = if kvBridge == null then 0 else kvBridge.maxLen
  var lastPromptCount = 0
  var lastGeneratedCount = 0

  def cq(x: Tensor): Unit = if x != null then try x.close() catch case _: Throwable => ()

  def detectDevice(): Unit =
    cudaAvailable = try torch.cuda_is_available() catch case _: Throwable => false
    if cudaAvailable then device = new Device(torch.kCUDA(), 0.toByte)
    torch.manual_seed(42L)

  def initTokenizer(): Unit =
    if dir == null then return
    val tokJson = dir.resolve("tokenizer.json")
    if java.nio.file.Files.exists(tokJson) then
      nativeTok = org.bytedeco.tokenizers.Tokenizer.fromFile(tokJson.toString)
    try fastTok = FastTokenizer.fromDirectory(dir)
    catch case _: Throwable => fastTok = null

  override def encode(s: String): Array[Int] =
    if nativeTok != null then
      val enc = nativeTok.encode(s, true)
      try enc.getIds() finally enc.close()
    else if fastTok != null then fastTok.encodeToIds(s, true)
    else throw new IllegalStateException(s"[$family] no tokenizer (dir=$dir)")

  override def decode(ids: Array[Int]): String =
    if ids == null || ids.isEmpty then return ""
    if nativeTok != null then
      try
        val s = nativeTok.decode(ids, ids.length, true)
        if s != null && s.nonEmpty then return s
      catch case _: Throwable => ()
    if fastTok != null then fastTok.decode(ids, true) else ""

  def eosIds: Set[Int] =
    val s = new HashSet[Int]()
    if cfg != null then
      if cfg.eosTokenId() >= 0 then s.add(cfg.eosTokenId())
    s

  def headDimOf: Int =
    if cfg.headDim() > 0 then cfg.headDim() else cfg.hiddenSize() / cfg.numAttentionHeads()

  /** Preallocated KV via JavaCPP DenseKvCache [1, nHeads, cap, headDim] views —
    * ModelingAttention.forwardCached writes in place (no cat) when it sees
    * capacity > positionOffset. nHeads (post-repeat) is required on GQA. */
  def ensureKv(capNeed: Int, proto: Tensor): Unit =
    if kvBridge == null then
      kvBridge = new DenseKvBridge(cfg.numHiddenLayers(), cfg.numAttentionHeads(), headDimOf,
        math.max(64, capNeed), device, proto.scalar_type())
    else kvBridge.ensure(capNeed)

  def advanceKv(totalLen: Long): Unit = if kvBridge != null then kvBridge.advanceTo(totalLen.toInt)
  def rewindKv(): Unit = if kvBridge != null then kvBridge.rewind()

  def closeKv(): Unit =
    if kvBridge != null then { kvBridge.close(); kvBridge = null }

  def idsTensor(ids: Array[Int]): Tensor =
    val t = Tensors.tensorOfInts(ids)
    if device != null && !device.is_cpu() then
      val m = t.to(device, t.scalar_type()); t.close(); m
    else t

  def argmaxLast(logits: Tensor): Int =
    val b = logits.select(0L, 0L)
    val last = b.select(0L, (b.size(0) - 1).toLong)
    val am = torch.argmax(last)
    try am.item_long().toInt finally { am.close(); last.close(); b.close() }

  /** Generic cached decode loop over a `forwardCachedStep(ids,pos)->logits`
    * function. Returns generated token ids (excluding prompt). */
  def decodeLoop(promptIds: Array[Int], maxNew: Int, step: (Tensor, Long) => Tensor): Array[Int] =
    if maxNew <= 0 then return Array.emptyIntArray
    rewindKv()
    val g = new NoGradGuard()
    try
      val out = scala.collection.mutable.ArrayBuffer.empty[Int]
      val eos = eosIds
      val idsT = idsTensor(promptIds)
      var logits: Tensor = null
      try logits = step(idsT.reshape(1L, promptIds.length.toLong), 0L)
      finally idsT.close()
      var nxt = argmaxLast(logits); cq(logits)
      out += nxt
      var pos = promptIds.length.toLong
      while out.length < maxNew && !eos.contains(nxt) do
        val one = idsTensor(Array(nxt))
        val one2 = one.reshape(1L, 1L)
        try logits = step(one2, pos) finally { one2.close(); one.close() }
        nxt = argmaxLast(logits); cq(logits)
        out += nxt; pos += 1
      lastPromptCount = promptIds.length; lastGeneratedCount = out.length
      out.toArray
    finally g.close()

  override def generateText(prompt: String, maxNew: Int): String =
    val ids = decodeLoop(encode(prompt), maxNew, (t, p) => forwardCachedStep(t, p))
    decode(ids)

  /** One cached forward: ids [1,T] long on `device` -> logits [1,T,V]. */
  def forwardCachedStep(ids: Tensor, pos: Long): Tensor

  def bindWeights(module: org.bytedeco.pytorch.nn.Module, weights: java.util.Map[String, Tensor], tiedSkip: Set[String]): WeightLoader.LoadReport =
    WeightLoader.bind(module, weights, WeightMap.identity(), WeightLoader.BindMode.ZERO_COPY, false, tiedSkip)

  override def close(): Unit =
    closeKv()
    try if nativeTok != null then nativeTok.close() catch case _: Throwable => ()
    try if fastTok != null then fastTok.close() catch case _: Throwable => ()
    try org.bytedeco.javacpp.Pointer.deallocateReferences() catch case _: Throwable => ()

/** HF key remap shared by the Llama-backbone families (Mistral/DeepSeek):
  * JavaCPP nests the backbone one level deeper than HF
  * (`model.model.*`, `model.lm_head.weight`). */
object LlamaKeyRemap:
  def apply(k: String): String =
    if k.startsWith("model.model.") then "model." + k.stripPrefix("model.model.")
    else if k == "model.lm_head.weight" then "lm_head.weight"
    else k

// ---------------------------------------------------------------------------
// Mistral: GQA + sliding-window attention + SwiGLU (HF MistralForCausalLM).
// JavaCPP MistralForCausalLM delegates to a LlamaForCausalLM backbone, so the
// cached path is backbone.forwardCached. Sliding window == full attention
// while pos < window (HF does the same); beyond the window we refuse rather
// than silently attending past it.
// ---------------------------------------------------------------------------
final class MistralPipeline(dir: Path) extends BasePipeline(dir):
  var backbone: LlamaForCausalLM = null
  override def family: String = "Mistral"

  def initModel(c: PretrainedConfig, bb: LlamaForCausalLM, dev: Device): Unit =
    cfg = c; backbone = bb; device = dev
    ensureKv(256, bb.model().embed_tokens.weight())

  override def open(): Unit =
    detectDevice(); initTokenizer()
    cfg = PretrainedConfig.fromDirectory(dir)
    backbone = new LlamaForCausalLM(cfg)
    val weights = Tensors.loadSafetensorsFast(dir, device, _ => true, k => LlamaKeyRemap(k))
    val skip = new HashSet[String]()
    if cfg.tieWordEmbeddings() then skip.add("lm_head.weight")
    val rep = bindWeights(backbone, weights, skip)
    println(s"[mistral] WEIGHTLOAD $rep slidingWindow=${cfg.slidingWindow()} heads=${cfg.numAttentionHeads()} kv=${cfg.numKeyValueHeads()}")
    try backbone.retieWordEmbeddings() catch case _: Throwable => ()
    backbone.eval()
    ensureKv(1024, backbone.model().embed_tokens.weight())

  override def forwardCachedStep(ids: Tensor, pos: Long): Tensor =
    val w = cfg.slidingWindow()
    if w > 0 && pos > w then throw new IllegalStateException(
      s"[mistral] position $pos exceeds sliding_window=$w; JavaCPP backbone has no sliding-window mask — refusing to generate incorrect attention")
    ensureKv((pos + ids.size(1)).toInt + 64, backbone.model().embed_tokens.weight())
    val r = backbone.forwardCached(ids, pos, kvK, kvV)
    try r.hiddenOrLogits finally advanceKv(pos + ids.size(1))

  override def describe: String =
    if cfg == null then s"Mistral(dir=$dir, not opened)"
    else s"Mistral(layers=${cfg.numHiddenLayers()} hidden=${cfg.hiddenSize()} heads=${cfg.numAttentionHeads()} kv=${cfg.numKeyValueHeads()} slidingWindow=${cfg.slidingWindow()} vocab=${cfg.vocabSize()})"

// ---------------------------------------------------------------------------
// GLM (GLM-4 / GLM-Edge): GQA + RoPE + SwiGLU. JavaCPP GlmForCausalLM has its
// own forwardCached; its MLP is FusedSwiGLU (single gate_up_proj), so HF
// gate_proj/up_proj pairs are concatenated along dim 0 at load time.
// ---------------------------------------------------------------------------
final class GlmPipeline(dir: Path) extends BasePipeline(dir):
  var model: GlmForCausalLM = null
  override def family: String = "GLM"

  def initModel(c: PretrainedConfig, m: GlmForCausalLM, dev: Device): Unit =
    cfg = c; model = m; device = dev
    ensureKv(256, m.model().embed_tokens.weight())

  private def fuseGateUp(weights: java.util.Map[String, Tensor]): Unit =
    var i = 0
    while i < cfg.numHiddenLayers() do
      val gk = s"model.layers.$i.mlp.gate_proj.weight"; val uk = s"model.layers.$i.mlp.up_proj.weight"
      val fk = s"model.layers.$i.mlp.gate_up_proj.weight"
      val g = weights.get(gk); val u = weights.get(uk)
      if g != null && u != null && weights.get(fk) == null then
        val vec = new org.bytedeco.pytorch.TensorVector(g, u)
        val fused = try torch.cat(vec, 0L) finally vec.close()
        weights.put(fk, fused)
        weights.remove(gk); weights.remove(uk)
        cq(g); cq(u)
      i += 1

  override def open(): Unit =
    detectDevice(); initTokenizer()
    cfg = PretrainedConfig.fromDirectory(dir)
    model = new GlmForCausalLM(cfg)
    val weights = Tensors.loadSafetensorsFast(dir, device)
    fuseGateUp(weights)
    val skip = new HashSet[String]()
    if cfg.tieWordEmbeddings() then skip.add("lm_head.weight")
    val rep = bindWeights(model, weights, skip)
    println(s"[glm] WEIGHTLOAD $rep layers=${cfg.numHiddenLayers()} heads=${cfg.numAttentionHeads()} kv=${cfg.numKeyValueHeads()} bias=${cfg.attentionBias()}")
    try model.eval() catch case _: Throwable => ()
    ensureKv(1024, model.model().embed_tokens.weight())

  override def forwardCachedStep(ids: Tensor, pos: Long): Tensor =
    ensureKv((pos + ids.size(1)).toInt + 64, model.model().embed_tokens.weight())
    val r = model.forwardCached(ids, pos, kvK, kvV)
    try r.hiddenOrLogits finally advanceKv(pos + ids.size(1))

  override def describe: String =
    if cfg == null then s"GLM(dir=$dir, not opened)"
    else s"GLM(layers=${cfg.numHiddenLayers()} hidden=${cfg.hiddenSize()} heads=${cfg.numAttentionHeads()} kv=${cfg.numKeyValueHeads()} headDim=${headDimOf} theta=${cfg.ropeTheta()} vocab=${cfg.vocabSize()})"

// ---------------------------------------------------------------------------
// DeepSeek: two regimes.
//  a) Dense llama-style checkpoints (DeepSeek-7B / DeepSeek-LLM): plain
//     Llama backbone cached decode — exact.
//  b) DeepSeekMoE checkpoints (standard GQA attention + fine-grained routed
//     experts + optional shared expert, sigmoid/softmax top-k routing):
//     attention/norms come from the JavaCPP Llama layers, the MoE FFN is
//     computed here directly from the safetensors weight Tensors.
//  MLA checkpoints (V2/V3/R1: q_a_proj / kv_a_proj_with_mqa / o_lora) have no
//  JavaCPP module — open() refuses with an explicit error instead of binding
//  mismatched shapes silently.
// ---------------------------------------------------------------------------
final class DeepSeekPipeline(dir: Path) extends BasePipeline(dir):
  var backbone: LlamaForCausalLM = null
  var moeW: java.util.Map[String, Tensor] = null
  var numExperts = 0
  var expertsPerTok = 0
  var moeScale = 1.0f
  var useSigmoidRouting = false
  override def family: String = "DeepSeek"

  private def hasMlaKeys(keys: Iterable[String]): Boolean =
    keys.exists(k => k.contains("q_a_proj") || k.contains("kv_a_proj") || k.contains("o_lora") || k.contains("q_b_proj"))

  def initModel(c: PretrainedConfig, bb: LlamaForCausalLM, weights: java.util.Map[String, Tensor], dev: Device, experts: Int, perTok: Int): Unit =
    cfg = c; backbone = bb; moeW = weights; device = dev
    numExperts = experts; expertsPerTok = perTok
    useSigmoidRouting = weights != null && (cfg.extra().containsKey("routed_scaling_factor") || weights.keySet().stream().anyMatch(k => k.contains("e_score_correction_bias")))
    val rsf = cfg.extra().get("routed_scaling_factor")
    if rsf != null then moeScale = rsf.toString.toFloat
    ensureKv(256, bb.model().embed_tokens.weight())

  override def open(): Unit =
    detectDevice(); initTokenizer()
    cfg = PretrainedConfig.fromDirectory(dir)
    val entries = Tensors.fastEntries(dir)
    val keys = entries.map(_._1)
    if hasMlaKeys(keys) then throw new IllegalStateException(
      "[deepseek] MLA checkpoint detected (q_a_proj/kv_a_proj_with_mqa/o_lora): JavaCPP has no MLA module, refusing to bind a mismatched dense backbone")
    backbone = new LlamaForCausalLM(cfg)
    // backbone sees HF keys directly (its params already use model.* / lm_head.*)
    val weights = Tensors.loadSafetensorsFast(dir, device)
    val hasExperts = keys.exists(k => k.contains(".mlp.experts."))
    if hasExperts then
      numExperts = cfg.numLocalExperts(); expertsPerTok = cfg.numExpertsPerTok()
      if numExperts <= 0 || expertsPerTok <= 0 then throw new IllegalStateException(
        s"[deepseek] MoE checkpoint but config num_local_experts=${cfg.numLocalExperts()} num_experts_per_tok=${cfg.numExpertsPerTok()}")
      moeW = weights
      useSigmoidRouting = cfg.extra().containsKey("routed_scaling_factor") || keys.exists(k => k.contains("e_score_correction_bias"))
      val rsf = cfg.extra().get("routed_scaling_factor"); if rsf != null then moeScale = rsf.toString.toFloat
      // bind only attention/norm/embed/lm_head parts into backbone (non-strict)
      val skip = new HashSet[String](); if cfg.tieWordEmbeddings() then skip.add("lm_head.weight")
      val rep = bindWeights(backbone, weights, skip)
      println(s"[deepseek] MoE custom path experts=$numExperts perTok=$expertsPerTok sigmoid=$useSigmoidRouting report=$rep")
    else
      val rep = bindWeights(backbone, weights, { val s2 = new HashSet[String](); if cfg.tieWordEmbeddings() then s2.add("lm_head.weight"); s2 })
      println(s"[deepseek] dense WEIGHTLOAD $rep")
    try backbone.retieWordEmbeddings() catch case _: Throwable => ()
    backbone.eval()
    ensureKv(1024, backbone.model().embed_tokens.weight())

  /** Tensor MoE FFN for one layer over flattened rows [N,H] -> [N,H]. */
  def moeForward(x2d: Tensor, layer: Int): Tensor =
    val H = x2d.size(1).toInt
    def shaped(w: Tensor, outD: Int, inD: Int): Tensor =
      if w.dim() == 2 then w else w.reshape(outD.toLong, inD.toLong)
    def closeShaped(orig: Tensor, sh: Tensor): Unit = if sh ne orig then sh.close()
    val gateW = moeW.get(s"model.layers.$layer.mlp.gate.weight")
    if gateW == null then throw new IllegalStateException(s"[deepseek] missing router weight for layer $layer")
    val corrT = moeW.get(s"model.layers.$layer.mlp.e_score_correction_bias")
    val gateWR = shaped(gateW, numExperts, H)
    val logits = torch.mm(x2d, gateWR.t())
    closeShaped(gateW, gateWR)
    var wtsT: Tensor = null
    var topIds: Tensor = null
    if useSigmoidRouting then
      val probs = torch.sigmoid(logits)
      val scored = if corrT == null then probs.clone() else probs.add(corrT)
      val pair = torch.topk(scored, expertsPerTok.toLong, 1L, true, true)
      scored.close()
      topIds = pair.get1()
      val topScores = pair.get0()
      val gathered = probs.gather(1L, topIds.contiguous())
      probs.close(); topScores.close()
      val wsum = gathered.sum(Array(1L), true, new ScalarTypeOptional())
      val inv = wsum.reciprocal()
      val norm = gathered.mul(inv); gathered.close(); inv.close(); wsum.close()
      if moeScale != 1.0f then
        val sc = new Scalar(moeScale.toDouble)
        try wtsT = norm.mul(sc) finally sc.close()
        norm.close()
      else wtsT = norm
    else
      val probs = torch.softmax(logits, 1L)
      val pair = torch.topk(probs, expertsPerTok.toLong, 1L, true, true)
      probs.close()
      topIds = pair.get1()
      val topVals = pair.get0()
      val wsum = topVals.sum(Array(1L), true, new ScalarTypeOptional())
      val inv = wsum.reciprocal()
      wtsT = topVals.mul(inv); topVals.close(); inv.close(); wsum.close()
    logits.close()
    val oo = new TensorOptions(x2d.scalar_type())
    try if device != null then oo.device(new org.bytedeco.pytorch.DeviceOptional(device)) finally {}
    val out = torch.zeros(Array(x2d.size(0), H.toLong), oo); oo.close()
    try
      var e = 0
      while e < numExperts do
        val gw = moeW.get(s"model.layers.$layer.mlp.experts.$e.gate_proj.weight")
        val uw = moeW.get(s"model.layers.$layer.mlp.experts.$e.up_proj.weight")
        val dw = moeW.get(s"model.layers.$layer.mlp.experts.$e.down_proj.weight")
        if gw != null && uw != null && dw != null then
          val eqM = torch.eq(topIds, new Scalar(e.toDouble))
          val rowMask = eqM.any(1L, false)
          val rows = torch.nonzero(rowMask)
          val nrows = rows.size(0)
          if nrows > 0 then
            val flat = rows.reshape(-1L)
            val rowsX = x2d.index_select(0L, flat)
            val gwR = shaped(gw, gw.numel().toInt / H, H)
            val uwR = shaped(uw, uw.numel().toInt / H, H)
            val g = torch.mm(rowsX, gwR.t())
            val u = torch.mm(rowsX, uwR.t()); rowsX.close()
            closeShaped(gw, gwR); closeShaped(uw, uwR)
            val sg = torch.silu(g); g.close()
            val act = sg.mul(u); sg.close(); u.close()
            val dwR = shaped(dw, H, dw.numel().toInt / H)
            val d = torch.mm(act, dwR.t()); act.close()
            closeShaped(dw, dwR)
            val wsel = eqM.to(wtsT.scalar_type()).mul(wtsT).sum(1L)
            val wrows = wsel.index_select(0L, flat); wsel.close()
            val scaled = d.mul(wrows.reshape(-1L, 1L)); d.close(); wrows.close()
            out.index_add_(0L, flat, scaled); scaled.close()
            flat.close()
            eqM.close()
          else eqM.close()
          rows.close(); rowMask.close()
        e += 1
      val sgW = moeW.get(s"model.layers.$layer.mlp.shared_expert.gate_proj.weight")
      val suW = moeW.get(s"model.layers.$layer.mlp.shared_expert.up_proj.weight")
      val sdW = moeW.get(s"model.layers.$layer.mlp.shared_expert.down_proj.weight")
      if sgW != null && suW != null && sdW != null then
        val sgR = shaped(sgW, sgW.numel().toInt / H, H)
        val suR = shaped(suW, suW.numel().toInt / H, H)
        val g = torch.mm(x2d, sgR.t())
        val u = torch.mm(x2d, suR.t())
        closeShaped(sgW, sgR); closeShaped(suW, suR)
        val sg = torch.silu(g); g.close()
        val act = sg.mul(u); sg.close(); u.close()
        val sdR = shaped(sdW, H, sdW.numel().toInt / H)
        val d = torch.mm(act, sdR.t()); act.close()
        closeShaped(sdW, sdR)
        out.add_(d); d.close()
    finally { topIds.close(); wtsT.close() }
    out

  override def forwardCachedStep(ids: Tensor, pos: Long): Tensor =
    ensureKv((pos + ids.size(1)).toInt + 64, backbone.model().embed_tokens.weight())
    if numExperts <= 0 then
      val r = backbone.forwardCached(ids, pos, kvK, kvV)
      try return r.hiddenOrLogits finally advanceKv(pos + ids.size(1))
    val gm = backbone.model()
    var x = gm.embed_tokens.forward(ids)
    var li = 0
    while li < gm.layers.size() do
      val layer = gm.layers.get(li)
      val h = layer.input_layernorm.forward(x)
      val att = layer.self_attn.forwardCached(h, pos, kvK(li), kvV(li))
      cq(h)
      val x1 = x.add(att(0)); cq(att(0)); cq(x)
      val h2 = layer.post_attention_layernorm.forward(x1)
      val B = x1.size(0); val T = x1.size(1); val H = x1.size(2)
      val h2f = h2.reshape(B * T, H); cq(h2)
      val moe = moeForward(h2f, li); h2f.close()
      val moe3 = moe.reshape(B, T, H); moe.close()
      val x2 = x1.add(moe3); cq(moe3); cq(x1)
      x = x2
      li += 1
    advanceKv(pos + ids.size(1))
    val hn = gm.norm.forward(x); cq(x)
    val logits = backbone.lmHead().forward(hn); cq(hn)
    logits

  override def describe: String =
    if cfg == null then s"DeepSeek(dir=$dir, not opened)"
    else s"DeepSeek(layers=${cfg.numHiddenLayers()} hidden=${cfg.hiddenSize()} heads=${cfg.numAttentionHeads()} kv=${cfg.numKeyValueHeads()} experts=$numExperts perTok=$expertsPerTok sigmoid=$useSigmoidRouting vocab=${cfg.vocabSize()})"

// ---------------------------------------------------------------------------
// MiniMax (M1/M2/01) and Kimi (K2): no JavaCPP module exists (MiniMax hybrid
// lightning/linear attention + sparse MoE; Kimi MLA latent attention +
// fine-grained sigmoid MoE). These pipelines parse config.json, inventory
// the safetensors keys, classify the architecture, and fail loudly in open()
// instead of binding mismatched weights into a dense backbone. describe()
// stays available for inspection without loading the model.
// ---------------------------------------------------------------------------
final class MiniMaxPipeline(dir: Path) extends BasePipeline(dir):
  override def family: String = "MiniMax"
  override def open(): Unit =
    detectDevice(); initTokenizer()
    cfg = PretrainedConfig.fromDirectory(dir)
    val entries = Tensors.fastEntries(dir)
    UnsupportedArch.requireGone("MiniMax", entries.map(_._1))
    throw new IllegalStateException("[minimax] unreachable")
  override def forwardCachedStep(ids: Tensor, pos: Long): Tensor =
    throw new IllegalStateException("[minimax] hybrid linear attention / MoE experts are not implemented on JavaCPP ModelingAttention")
  override def describe: String =
    if dir == null then "MiniMax(no dir)"
    else
      val ro = UnsupportedArch.describeEntries("MiniMax", if cfg != null then cfg else PretrainedConfig.fromDirectory(dir), Tensors.fastEntries(dir).map(_._1))
      ro

final class KimiPipeline(dir: Path) extends BasePipeline(dir):
  override def family: String = "Kimi"
  override def open(): Unit =
    detectDevice(); initTokenizer()
    cfg = PretrainedConfig.fromDirectory(dir)
    val entries = Tensors.fastEntries(dir)
    UnsupportedArch.requireGone("Kimi", entries.map(_._1))
    throw new IllegalStateException("[kimi] unreachable")
  override def forwardCachedStep(ids: Tensor, pos: Long): Tensor =
    throw new IllegalStateException("[kimi] MLA latent attention is not implemented (no JavaCPP MLA module)")
  override def describe: String =
    if dir == null then "Kimi(no dir)"
    else UnsupportedArch.describeEntries("Kimi", if cfg != null then cfg else PretrainedConfig.fromDirectory(dir), Tensors.fastEntries(dir).map(_._1))

object UnsupportedArch:
  def classify(keys: Iterable[String]): List[String] =
    val out = scala.collection.mutable.ArrayBuffer.empty[String]
    if keys.exists(k => k.contains("q_a_proj") || k.contains("kv_a_proj") || k.contains("o_lora") || k.contains("q_b_proj")) then out += "MLA latent attention"
    if keys.exists(k => k.contains(".experts.")) then out += "routed MoE experts"
    if keys.exists(k => k.contains("A_log") || k.contains("dt_bias") || k.endsWith(".in_proj.weight") || k.contains(".in_proj.")) then out += "hybrid linear/lightning attention"
    if keys.exists(k => k.contains("rotary_emb.inv_freq") || k.contains("embedding.word_embeddings") || k.contains("decoder.layers.")) then out += "non-Llama parameter layout"
    out.toList

  def requireGone(family: String, keys: Iterable[String]): Unit =
    val hits = classify(keys)
    if hits.nonEmpty then throw new IllegalStateException(
      s"[$family] unsupported checkpoint architecture: ${hits.mkString(", ")} — no matching JavaCPP module; refusing to bind mismatched weights")

  def describeEntries(family: String, c: PretrainedConfig, keys: Iterable[String]): String =
    val hits = classify(keys)
    s"$family(layers=${c.numHiddenLayers()} hidden=${c.hiddenSize()} heads=${c.numAttentionHeads()} kv=${c.numKeyValueHeads()} experts=${c.numLocalExperts()} perTok=${c.numExpertsPerTok()} vocab=${c.vocabSize()} unsupported=[${hits.mkString(",")}])"

/** Family factory + config.json model_type detection. */
object Pipelines:
  def detect(dir: Path): String =
    val cj = dir.resolve("config.json")
    if !java.nio.file.Files.exists(cj) then return "unknown"
    val txt = new String(java.nio.file.Files.readAllBytes(cj), java.nio.charset.StandardCharsets.UTF_8)
    val mt = try new org.json.JSONObject(txt).optString("model_type", "").toLowerCase(java.util.Locale.ROOT)
    catch case _: Throwable => ""
    if mt.contains("mistral") then "Mistral"
    else if mt.contains("glm") || mt.contains("chatglm") then "GLM"
    else if mt.contains("deepseek") then "DeepSeek"
    else if mt.contains("kimi") || mt.contains("moonshot") then "Kimi"
    else if mt.contains("minimax") || mt.contains("ababa") then "MiniMax"
    else if mt.contains("qwen") then "Qwen"
    else if mt.nonEmpty then mt else "unknown"

  def open(family: String, dir: Path): TextPipeline =
    family match
      case "Mistral" => val p = new MistralPipeline(dir); p.open(); p
      case "GLM" => val p = new GlmPipeline(dir); p.open(); p
      case "DeepSeek" => val p = new DeepSeekPipeline(dir); p.open(); p
      case "MiniMax" => new MiniMaxPipeline(dir)
      case "Kimi" => new KimiPipeline(dir)
      case "Qwen" =>
        val q = new QwenPipeline(dir); q.open()
        new TextPipeline:
          override def family: String = "Qwen"
          override def open(): Unit = ()
          override def encode(s: String): Array[Int] = q.encode(s)
          override def decode(ids: Array[Int]): String = q.decode(ids)
          override def generateText(prompt: String, maxNew: Int): String = q.generateText(prompt, maxNew)
          override def generateBatch(prompts: Seq[String], maxNew: Int, batchSize: Int = 20): (List[String], List[Int], List[Int]) = q.generateBatch(prompts, maxNew, batchSize)
          override def describe: String = s"Qwen(dir=$dir)"
          override def close(): Unit = q.close()
      case other => throw new IllegalArgumentException(s"unknown pipeline family: $other (expected Mistral/GLM/DeepSeek/MiniMax/Kimi/Qwen)")
