package org.bytedeco.inferpeak

import org.bytedeco.pytorch.{Device, Tensor}
import org.bytedeco.pytorch.global.torch.ScalarType
import org.bytedeco.pytorch.llm.kvcache.{DenseKvCache, PagedKvCache}

/** Bridge to JavaCPP `org.bytedeco.pytorch.llm.kvcache.DenseKvCache`.
  *
  * Why this is faster than the previous hand-rolled buffers for the
  * single-sequence cached path: ModelingAttention.forwardCached detects a
  * preallocated buffer (`pastK.size(2) > positionOffset`) and writes new
  * K/V *in place* via narrow+copy_ — zero cat, O(1) write per token,
  * zero-copy narrow views for attention. DenseKvCache owns that layout
  * ([H,maxLen,D] per layer, exposed as [1,H,maxLen,D] raw views), grows by
  * doubling (amortized), and `advance` is O(1). The old inferpeak buffers
  * did the same writes but reallocated+copied the whole pool on every
  * capacity doubling trigger and had no growth policy.
  *
  * Batched QwenPipeline keeps its own [B,Hkv,cap,D] buffers: DenseKvCache
  * is single-sequence, and Qwen needs per-row positions + GQA SDPA views.
  * PagedKvCache (JavaCPP) suits multi-session prefix sharing but pays a
  * gather(cat) per layer per step on the decode path — measured slower
  * for single-stream decode; see KvCacheBench in parity.
  */
final class DenseKvBridge(val numLayers: Int, val numHeads: Int, val headDim: Int, cap: Int, device: Device, dtype: ScalarType):
  val cache: DenseKvCache = new DenseKvCache(numLayers, numHeads, headDim, math.max(64, cap), device, dtype)
  private var kViews: Array[Tensor] = Array.empty
  private var vViews: Array[Tensor] = Array.empty
  refreshViews()

  private def closeViews(): Unit =
    for t <- kViews do if t != null then try t.close() catch case _: Throwable => ()
    for t <- vViews do if t != null then try t.close() catch case _: Throwable => ()
    kViews = Array.empty; vViews = Array.empty

  private def refreshViews(): Unit =
    closeViews()
    // Enterprise-hardened DenseKvCache: per-layer raw views (rawKView/rawVView)
    // avoid allocating throwaway arrays on every refresh.
    kViews = Array.tabulate(numLayers)(i => cache.rawKView(i))
    vViews = Array.tabulate(numLayers)(i => cache.rawVView(i))

  def position: Int = cache.position()
  def maxLen: Int = cache.maxLen()

  /** Ensure capacity >= capNeed (grows by doubling inside DenseKvCache). */
  def ensure(capNeed: Int): Unit =
    if maxLen < capNeed then
      val before = maxLen
      cache.ensureCapacity(math.max(1, capNeed - position))
      if maxLen != before then refreshViews()

  def pastK: Array[Tensor] = kViews
  def pastV: Array[Tensor] = vViews

  /** Advance cursor after attention wrote in-place into the raw views. */
  def advanceTo(totalLen: Int): Unit =
    val delta = totalLen - position
    if delta > 0 then cache.advance(delta)

  def rewind(): Unit = cache.rewind()
  def truncateTo(len: Int): Unit = cache.truncate(len)
  def remaining: Long = cache.remainingCapacity()
  def usedBytes: Long = cache.usedBytes()
  def allocatedBytes: Long = cache.allocatedBytes()
  def commits: Long = cache.commitCount.sum()
  def tokensCommitted: Long = cache.tokensCommitted.sum()
  def reuseForNext(): Unit = cache.rewind() // zero-alloc reuse of the same pool
  def describe: String = cache.toString + s" commits=$commits toks=$tokensCommitted usedMB=${usedBytes >> 20} closed=${cache.isClosed()}"

  def close(): Unit =
    closeViews()
    try cache.close() catch case _: Throwable => ()

object KvCacheBench:
  /** Micro-benchmarks (CPU, tiny geometry): old-style full-pool realloc copy
    * vs DenseKvCache grow+advance. Returns (oldNsPerOp, newNsPerOp). */
  def benchGrowCopy(layers: Int, heads: Int, dim: Int, cap: Int, steps: Int): (Long, Long) =
    val dev = Tensors.cpuDevice
    // old style: allocating a fresh [1,H,cap,D] pool per layer per grow trigger
    var t0 = System.nanoTime()
    var i = 0
    while i < steps do
      var l = 0
      while l < layers do
        val t = Tensors.zeros(Array(1L, heads.toLong, cap.toLong, dim.toLong), ScalarType.Float, null)
        t.close(); l += 1
      i += 1
    val oldNs = (System.nanoTime() - t0) / steps
    // new style: one DenseKvCache, advance in place (views are reused)
    val bridge = new DenseKvBridge(layers, heads, dim, cap, dev, ScalarType.Float)
    t0 = System.nanoTime()
    i = 0
    while i < steps do
      bridge.cache.rewind()
      bridge.advanceTo(cap)
      i += 1
    val newNs = (System.nanoTime() - t0) / steps
    bridge.close()
    (oldNs, newNs)

  /** Append-1-token cost: JavaCPP PagedKvCache (append+gather cat) vs DenseKvCache commit.
    * Returns (pagedNsPerStep, denseNsPerStep) for `steps` single-token appends over `layers`. */
  def benchPagedVsDense(layers: Int, heads: Int, dim: Int, steps: Int): (Long, Long) =
    val dev = Tensors.cpuDevice
    val opts = new org.bytedeco.pytorch.TensorOptions(ScalarType.Float)
    opts.device(new org.bytedeco.pytorch.DeviceOptional(dev))
    val paged = new PagedKvCache(layers, heads, dim, 16, 1024, opts); opts.close()
    val seq = paged.createSequence()
    val k1 = Array.tabulate(layers)(_ => Tensors.zeros(Array(heads.toLong, dim.toLong), ScalarType.Float, null))
    val v1 = k1.map(_.clone())
    val t0p = System.nanoTime()
    var i = 0
    while i < steps do
      paged.append(seq, i, k1, v1)
      val g = paged.gather(seq, 0); g(0).close(); g(1).close()
      i += 1
    val pagedNs = (System.nanoTime() - t0p) / steps
    paged.releaseSequence(seq); paged.close()
    k1.foreach(_.close()); v1.foreach(_.close())
    val dense = new DenseKvBridge(layers, heads, dim, steps + 64, dev, ScalarType.Float)
    val kd = Array.tabulate(layers)(_ => Tensors.zeros(Array(1L, heads.toLong, 1L, dim.toLong), ScalarType.Float, null))
    val vd = kd.map(_.clone())
    val t0d = System.nanoTime()
    i = 0
    while i < steps do
      dense.cache.commit(kd, vd)
      i += 1
    val denseNs = (System.nanoTime() - t0d) / steps
    dense.close(); kd.foreach(_.close()); vd.foreach(_.close())
    (pagedNs, denseNs)
