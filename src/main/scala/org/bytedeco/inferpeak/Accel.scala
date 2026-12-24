package org.bytedeco.inferpeak

import org.bytedeco.pytorch.{Device, DoubleOptional, Scalar, Tensor, TensorOptional}
import org.bytedeco.pytorch.global.torch
import scala.collection.mutable

/** Acceleration essence distilled from inferrax + llama.cpp + llmfit +
  * strata + Splash/LM Studio, expressed as portable PyTorch-Tensor ops:
  *
  *  - inferrax: single command stream / fused kernels (RMSNorm+SwiGLU,
  *    RoPE+QKVnorm, delta-rule), quantized GEMV (decode) vs GEMM (prefill)
  *    dispatch, selective expert residency (bounded SLRU), DFlash2/MTP
  *    speculative verification, on-load quantization, prefix snapshots.
  *  - llama.cpp: mmap weights, GEMV decode path, quantized block matrices,
  *    KV-cache reuse, batched prefill (prompt processing vs token generation).
  *  - llmfit: hardware-fit planning (VRAM/RAM -> quant + ctx + batch plan).
  *  - strata: tiered expert placement (GPU/CPU/disk), chunked prefill,
  *    paged KV blocks, speculative span repair accounting.
  *  - Splash (LM Studio): fast safetensors mmap load + warm resident set.
  *
  * All compute here is Tensor ops; host arrays appear only for token ids,
  * block-table indices and planner scalars. */
object FusedOps:
  /** Fused RMSNorm (inferrax single-kernel norm) with optional +offset weight. */
  def rmsNorm(x: Tensor, w: Tensor, eps: Double, offset: Float = 0f): Tensor =
    val size = x.size(x.dim() - 1)
    if offset == 0f then torch.rms_norm(x, Array(size), new TensorOptional(w), new DoubleOptional(eps))
    else { val w1 = w.add(new Scalar(offset.toDouble)); try torch.rms_norm(x, Array(size), new TensorOptional(w1), new DoubleOptional(eps)) finally w1.close() }
  /** Fused SwiGLU MLP: silu(gate)*up @ down^T (inferrax swiglu.rs essence). */
  def swigluMLP(x: Tensor, gateW: Tensor, upW: Tensor, downW: Tensor): Tensor =
    val g = x.mm(gateW.t()); val u = x.mm(upW.t())
    val s = torch.silu(g); g.close()
    val h = s.mul(u); s.close(); u.close()
    val y = h.mm(downW.t()); h.close(); y
  /** Fused QKV norm+RoPE rotate-half (llama.cpp rope + qwen qk-norm fusion). */
  def qkNormRope(q: Tensor, k: Tensor, qW: Tensor, kW: Tensor, cos: Tensor, sin: Tensor, eps: Double): (Tensor, Tensor) =
    val qn = rmsNorm(q, qW, eps); val kn = rmsNorm(k, kW, eps)
    (applyRope(qn, cos, sin), applyRope(kn, cos, sin))
  def applyRope(x: Tensor, cos: Tensor, sin: Tensor): Tensor =
    val half = x.size(x.dim() - 1) / 2
    val x1 = x.narrow(x.dim() - 1, 0L, half); val x2 = x.narrow(x.dim() - 1, half, half)
    val nx2 = x2.mul(new Scalar(-1.0)); x2.close()
    val rot = Tensors.cat(Seq(nx2, x1), x.dim() - 1); nx2.close(); x1.close()
    val a = x.mul(cos); val b = rot.mul(sin); rot.close()
    val y = a.add(b); a.close(); b.close(); y
  /** Greedy argmax over last dim without materializing host logits per row. */
  def greedyNext(logits: Tensor): Tensor = { val o = new org.bytedeco.pytorch.LongOptional(logits.dim() - 1); try torch.argmax(logits, o, false) finally o.close() }

/** Paged KV cache (vLLM/strata essence adopted by llama.cpp-style engines):
  * block table + free list; sequences share prefix blocks copy-on-write. */
final class PagedKvCache(val blockSize: Int, val maxBlocks: Int):
  require(blockSize > 0 && maxBlocks > 0, "paged KV params")
  private val free = mutable.Queue.empty[Int]; (maxBlocks - 1 to 0 by -1).foreach(free.enqueue(_))
  private val tables = mutable.Map.empty[String, Array[Int]]
  private val refCounts = new Array[Int](maxBlocks)
  def allocate(seq: String, nTokens: Int): Array[Int] =
    val nBlocks = (nTokens + blockSize - 1) / blockSize
    if free.size < nBlocks then throw new IllegalStateException(s"KV blocks exhausted: need $nBlocks have ${free.size}")
    val blocks = Array.fill(nBlocks)(-1)
    var i = 0; while i < nBlocks do { blocks(i) = free.dequeue(); refCounts(blocks(i)) = 1; i += 1 }
    tables(seq) = blocks; blocks
  def sharePrefix(srcSeq: String, prefixBlocks: Int): Array[Int] =
    val src = tables.getOrElse(srcSeq, throw new IllegalArgumentException(s"unknown seq $srcSeq"))
    val shared = src.take(math.min(prefixBlocks, src.length)).clone()
    shared.foreach(b => refCounts(b) += 1)
    shared
  def freeSeq(seq: String): Unit =
    tables.remove(seq).foreach { blocks =>
      blocks.foreach { b => if b >= 0 then { refCounts(b) -= 1; if refCounts(b) == 0 then free.enqueue(b) } }
    }
  def blockTable(seq: String): Array[Int] = tables.getOrElse(seq, Array.emptyIntArray)
  def freeBlocks: Int = free.size
  def statsJson: String = s"{\"blocks_total\":$maxBlocks,\"blocks_free\":${free.size},\"sequences\":${tables.size}}"

/** Prefix cache (llama.cpp prompt cache + inferrax snapshot essence):
  * content-hash of token blocks -> resident block ids, LRU eviction. */
final class PrefixCache(val capacityBlocks: Int, val blockSize: Int = 16):
  private val entries = new java.util.LinkedHashMap[Long, Int](16, 0.75f, true)
  private var hits = 0L; private var misses = 0L
  private def blockHash(tokens: Array[Int], start: Int, prev: Long): Long =
    var h = prev * 1099511628211L ^ 1469598103934665603L
    var i = start; val end = math.min(tokens.length, start + blockSize)
    while i < end do { h ^= (tokens(i).toLong + 0x9e3779b97f4a7c15L); h *= 1099511628211L; i += 1 }
    h
  def lookup(tokens: Array[Int]): Int =
    var matched = 0; var h = 0L; var pos = 0
    var done = false
    while !done && pos + blockSize <= tokens.length do
      h = blockHash(tokens, pos, h)
      if entries.containsKey(h) then { matched += blockSize; pos += blockSize } else done = true
    if matched > 0 then hits += 1 else misses += 1
    matched
  def insert(tokens: Array[Int], blockIds: Array[Int]): Unit =
    var h = 0L; var pos = 0; var bi = 0
    while pos + blockSize <= tokens.length && bi < blockIds.length do
      h = blockHash(tokens, pos, h); entries.put(h, blockIds(bi)); pos += blockSize; bi += 1
    while entries.size > capacityBlocks do { val it = entries.keySet().iterator(); if it.hasNext then { it.next(); it.remove() } }
  def statsJson: String = s"{\"hits\":$hits,\"misses\":$misses,\"blocks\":${entries.size}}"

/** Expert residency tiers (strata tier planner + inferrax experts.rs):
  * hot experts GPU-resident under a byte budget, cold dispatched to CPU. */
final class ExpertTierPlanner(val gpuBudgetBytes: Long):
  private final case class Tier(var bytes: Long = 0L, var hits: Long = 0L, var misses: Long = 0L)
  private val gpu = Tier(); private val cpu = Tier()
  private val resident = mutable.Set.empty[String]
  def touch(expert: String, expertBytes: Long): String =
    if resident.contains(expert) then { gpu.hits += 1; "gpu" }
    else if gpu.bytes + expertBytes <= gpuBudgetBytes then { resident += expert; gpu.bytes += expertBytes; gpu.misses += 1; "gpu" }
    else { cpu.hits += 1; "cpu" }
  def statsJson: String =
    s"{\"gpu_resident_bytes\":${gpu.bytes},\"gpu_hits\":${gpu.hits},\"cpu_hits\":${cpu.hits},\"resident_experts\":${resident.size}}"

/** Hardware fit planner (llmfit essence): given memory budgets and a model
  * size, pick quant format / context / batch that fits, preferring the
  * highest-quality format whose weights + KV estimate fit. */
object HardwareFit:
  final case class Plan(format: QuantFormat, contextLen: Int, batch: Int, estWeightBytes: Long, estKvBytes: Long, fits: Boolean)
  def estimateKvBytes(layers: Int, kvHeads: Int, headDim: Int, ctx: Int, dtypeBytes: Int = 2): Long =
    2L * layers * kvHeads * headDim * ctx * dtypeBytes
  def plan(paramCount: Long, layers: Int, kvHeads: Int, headDim: Int, vramBytes: Long, ctx: Int, batch: Int): Plan =
    val order = Array(QuantFormat.BF16, QuantFormat.INT8_ROW, QuantFormat.MXFP8, QuantFormat.INT4_ROW, QuantFormat.MXFP4, QuantFormat.NVFP4)
    var best: Plan = null
    for f <- order if best == null || !best.fits do
      val wb = (paramCount * f.bitsPerWeight / 8).toLong
      val kv = estimateKvBytes(layers, kvHeads, headDim, ctx) * math.max(1, batch)
      val fits = wb + kv <= vramBytes
      val cand = Plan(f, ctx, batch, wb, kv, fits)
      if best == null || (fits && !best.fits) then best = cand
    if best == null then Plan(QuantFormat.NVFP4, ctx, batch, (paramCount * 4.5 / 8).toLong, estimateKvBytes(layers, kvHeads, headDim, ctx) * batch, false) else best
  /** Chunked-prefill sizing (strata/inferrax prefill.rs essence). */
  def chunkedPrefill(totalTokens: Int, tokenBudget: Int, outerMax: Int = 24576): Array[Long] =
    val out = mutable.ArrayBuffer.empty[Long]; var rem = totalTokens.toLong
    while rem > 0 do { val p = math.min(math.min(rem, tokenBudget.toLong), outerMax.toLong); out += p; rem -= p }
    out.toArray
