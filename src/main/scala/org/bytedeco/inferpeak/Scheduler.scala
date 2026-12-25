package org.bytedeco.inferpeak

import scala.math.{max, min, abs}
import org.json.JSONObject
import org.bytedeco.pytorch.{Scalar, Tensor}
import org.bytedeco.pytorch.global.torch
import org.bytedeco.pytorch.global.torch.ScalarType

/** One planned step for a sequence. `toks` is the exact chunk Tensor view
  * materialized for this step (also stored in the batch plan Tensor). */
final case class Feed(id: String, toks: Tensor, emit: Boolean):
  def toksArray: Array[Int] = Tensors.toIntArray(toks)

final case class SchedEvent(id: String, token: Option[Int], finished: Boolean, error: Option[String])

/** Tensor-first continuous-batching scheduler (vLLM-style).
  *
  * All hot-path state lives in preallocated `torch.Tensor`s, mirroring how
  * production engines (vLLM/SGLang/Splash) keep scheduling metadata on the
  * Tensor side instead of JVM collections:
  *  - each sequence owns a preallocated `[ctx]` Long token Tensor plus a
  *    `[meta]` Long Tensor `[len, fed, emitted, maxNew, promptLen]`;
  *  - the running batch is a `[maxSeq]` Long slot-index Tensor;
  *  - `plan()` materializes a `[B, budget]` padded token Tensor + scalar
  *    meta Tensors (seq slots, lengths, emit flags, per-row offsets);
  *  - the prefix cache is a ring of `[cap, maxCacheLen]` Long rows with
  *    `[len]` meta, LCP computed with Tensor elementwise ops (eq/cumprod).
  *
  * JVM arrays appear only at the public API boundary (token ids in/out),
  * never as internal sequence storage. Sequence ids are kept in a plain
  * slot -> id map (strings have no Tensor representation) — everything
  * numeric is a Tensor.
  */
class Scheduler private(val vocab: Int, stop: List[Int], val ctx: Long, val maxSeq: Int, val budget: Int, var cap: Int):

  private val InitialCap = 64L
  private val seqCap0: Long = if ctx > 0 then min(ctx, 131072L) else InitialCap

  private final class SeqState(val slot: Int):
    val id: String = slotsId.get(slot)
    var tokens: Tensor = Tensors.zeros(Array(seqCap0, 1L), ScalarType.Long, null) // [cap,1] growable flat
    var meta: Tensor = Tensors.zeros(Array(5L), ScalarType.Long, null) // len,fed,emitted,maxNew,promptLen
    var alive: Boolean = true
    def len: Int = Tensors.scalarLong(meta.select(0L, 0L)).toInt
    def fed: Int = Tensors.scalarLong(meta.select(0L, 1L)).toInt
    def emitted: Int = Tensors.scalarLong(meta.select(0L, 2L)).toInt
    def maxNew: Int = Tensors.scalarLong(meta.select(0L, 3L)).toInt
    def promptLen: Int = Tensors.scalarLong(meta.select(0L, 4L)).toInt
    def setLen(v: Int): Unit = setMeta(0, v)
    def setFed(v: Int): Unit = setMeta(1, v)
    def setEmitted(v: Int): Unit = setMeta(2, v)
    private def setMeta(i: Int, v: Int): Unit = putIdx(meta, i, v.toDouble)

  // slot registry: slot -> id (strings only), slot -> SeqState
  private val slotsId = new java.util.HashMap[Int, String]()
  private val slotsSeq = new java.util.HashMap[Int, SeqState]()
  private var nextSlot = 0

  // waiting queue as Long Tensor ring [capSlots, 2] (slot, enqueueCounter)
  private var waitBuf: Tensor = Tensors.full(Array(maxSeq.toLong, 2L), -1.0, ScalarType.Long, null)
  private var waitHead = 0; private var waitTail = 0; private var waitCtr = 0L
  def waitingSize: Int = waitTail - waitHead

  // running batch: Long Tensor [maxSeq] slot ids, -1 empty
  private val runningSlots: Tensor = Tensors.full(Array(maxSeq.toLong), -1.0, ScalarType.Long, null)
  private val runningFlag: Tensor = Tensors.zeros(Array(maxSeq.toLong), ScalarType.Long, null) // 1 if occupied
  def runningSize: Int =
    try runningFlag.sum().item_long().toInt
    catch case _: Throwable => 0

  // stop tokens Long Tensor (sorted unique in-range)
  private val stopT: Tensor =
    val st = stop.map(_.toLong).distinct.sorted
    if st.isEmpty then Tensors.zeros(Array(0L), ScalarType.Long, null) else Tensors.tensorOfLongs(st.toArray)
  private val stopSet: Set[Int] = stop.toSet

  // prefix cache: ring rows [cap, cacheMax] + meta [len] Long Tensor, FIFO
  private val cacheMaxLen = 8192
  private var cacheBuf: Tensor = if cap > 0 then Tensors.zeros(Array(cap.toLong, cacheMaxLen.toLong), ScalarType.Long, null) else null
  private var cacheMeta: Tensor = if cap > 0 then Tensors.zeros(Array(cap.toLong), ScalarType.Long, null) else null
  private var cacheHead = 0 // oldest row index
  private var cacheCount = 0
  private var hits = 0L; private var misses = 0L; private var readTokens = 0L
  private var poisoned = ""

  // pending cancellation events: meta Long Tensor growable chunks + ids list (strings)
  private val pendingIds = new java.util.ArrayList[String]()
  private var pendBuf: Tensor = Tensors.zeros(Array(16L, 2L), ScalarType.Long, null) // token, finished
  private var pendN = 0

  // current plan
  private var planToks: Tensor = null     // [B,budget] padded
  private var planLens: Tensor = null     // [B] chunk lengths
  private var planEmit: Tensor = null     // [B] 0/1
  private var planSlots: Tensor = null    // [B] seq slot ids
  private var planB = 0
  private var planActive = false

  private var lastMissLcp = 0; private var lastMissCachedLen = 0

  def closeStr(t: Tensor): Unit = if t != null then try t.close() catch case _: Throwable => ()

  /** Scalar write at flat index `idx` along dim 0 via narrow+copy_ (Tensor-native;
    * avoids TensorIndexArrayRef empty-index pitfalls in JavaCPP). */
  private def putIdx(t: Tensor, idx: Int, v: Double): Unit =
    val src = Tensors.full(Array(1L), v, ScalarType.Long, null)
    val dst = t.narrow(0, idx.toLong, 1L)
    val flat = dst.reshape(-1L)
    try flat.copy_(src) finally { flat.close(); dst.close(); src.close() }

  private def checkPoison(): Unit = if poisoned.nonEmpty then throw new IllegalStateException("scheduler invalid after internal failure: " + poisoned)

  // ---------- sequence token Tensor helpers ----------

  private def ensureTokens(s: SeqState, need: Int): Unit =
    val cur = s.tokens.size(0)
    if need.toLong > cur then
      var nc = max(cur * 2, InitialCap)
      while nc < need.toLong do nc *= 2
      val nt = Tensors.zeros(Array(nc, 1L), ScalarType.Long, null)
      val cp = nt.narrow(0, 0L, cur)
      try cp.copy_(s.tokens) finally cp.close()
      s.tokens.close(); s.tokens = nt

  private def appendToken(s: SeqState, tok: Int): Unit =
    val l = s.len
    ensureTokens(s, l + 1)
    putIdx(s.tokens, l, tok.toDouble)
    s.setLen(l + 1)

  private def appendTokens(s: SeqState, toks: Array[Int]): Unit =
    if toks.isEmpty then return
    val l = s.len
    ensureTokens(s, l + toks.length)
    val src = Tensors.tensorOfInts(toks)
    val dst = s.tokens.narrow(0, l.toLong, toks.length.toLong)
    val dstF = dst.reshape(-1L)
    try dstF.copy_(src) finally { dstF.close(); dst.close(); src.close() }
    s.setLen(l + toks.length)

  private def tokensSlice(s: SeqState, from: Int, n: Int): Tensor =
    val v = s.tokens.narrow(0, from.toLong, n.toLong)
    try v.reshape(n.toLong).clone() finally v.close()

  private def tokensPrefix(s: SeqState, n: Int): Tensor = tokensSlice(s, 0, n)

  private def lcpTensor(a: Tensor, b: Tensor, amax: Int, bmax: Int): Int =
    val n = min(amax, bmax)
    if n <= 0 then return 0
    val av = a.narrow(0, 0L, n.toLong)
    val bv = b.narrow(0, 0L, n.toLong)
    try
      val eq = torch.eq(av, bv)
      try
        val prod = torch.cumprod(eq.to(ScalarType.Long), 0L)
        try prod.sum().item_long().toInt finally prod.close()
      finally eq.close()
    finally { av.close(); bv.close() }

  // ---------- prefix cache ----------

  private def cacheRowIdx(i: Int): Int = (cacheHead + i) % cap

  private def cacheInsert(toks: Tensor, n: Int): Unit =
    if cap <= 0 || n <= 0 || cacheBuf == null then return
    val take = min(n, cacheMaxLen)
    // dedup exact prefix: LCP == existing len && existing len == take -> move to newest
    var i = 0
    while i < cacheCount do
      val row = cacheBuf.select(0L, cacheRowIdx(i).toLong)
      val elen = Tensors.scalarLong(cacheMeta.select(0L, cacheRowIdx(i).toLong)).toInt
      val isDup = elen == take && lcpTensor(row, toks, take, elen) == take
      row.close()
      if isDup then
        // reinsert as newest: overwrite oldest rotation by removing this row from ring order
        // simplest correct approach: shift rows (cap is small)
        cacheRemoveAt(i)
        i = cacheCount // break-ish
      else i += 1
    if cacheCount >= cap then
      { cacheHead = (cacheHead + 1) % cap; cacheCount -= 1 }
    val dstRow = cacheRowIdx(cacheCount)
    val dst = cacheBuf.select(0L, dstRow.toLong)
    val src = toks.narrow(0, 0L, take.toLong)
    try dst.narrow(0, 0L, take.toLong).copy_(src) finally { src.close(); dst.close() }
    putIdx(cacheMeta, dstRow, take.toDouble)
    cacheCount += 1

  private def cacheRemoveAt(pos: Int): Unit =
    var i = pos
    while i < cacheCount - 1 do
      val a = cacheBuf.select(0L, cacheRowIdx(i).toLong)
      val b = cacheBuf.select(0L, cacheRowIdx(i + 1).toLong)
      try a.copy_(b) finally { a.close(); b.close() }
      val la = Tensors.scalarLong(cacheMeta.select(0L, cacheRowIdx(i + 1).toLong))
      putIdx(cacheMeta, cacheRowIdx(i), la.toDouble)
      i += 1
    cacheCount -= 1

  private def cacheLookup(prompt: Tensor, promptLen: Int): Int =
    if cap <= 0 || cacheBuf == null || promptLen == 0 then return 0
    var bestIdx = -1; var bestLen = -1; var i = 0
    while i < cacheCount do
      val row = cacheBuf.select(0L, cacheRowIdx(i).toLong)
      val elen = Tensors.scalarLong(cacheMeta.select(0L, cacheRowIdx(i).toLong)).toInt
      val l = if elen > 0 then lcpTensor(prompt, row, promptLen, elen) else 0
      row.close()
      if elen > 0 && l == elen && elen < promptLen && elen > bestLen then { bestIdx = cacheRowIdx(i); bestLen = elen }
      i += 1
    if bestIdx >= 0 then
      val rowT = cacheBuf.select(0L, bestIdx.toLong)
      try
        val keep = rowT.clone()
        // remove that entry from ring
        var pos = 0; var found = false
        while pos < cacheCount && !found do { if cacheRowIdx(pos) == bestIdx then found = true else pos += 1 }
        if found then cacheRemoveAt(pos)
        // reinsert as newest
        if cacheCount >= cap then { cacheHead = (cacheHead + 1) % cap; cacheCount -= 1 }
        val dstRow = cacheRowIdx(cacheCount)
        val dst = cacheBuf.select(0L, dstRow.toLong)
        try dst.narrow(0, 0L, bestLen.toLong).copy_(keep.narrow(0, 0L, bestLen.toLong)) finally dst.close()
        putIdx(cacheMeta, dstRow, bestLen.toDouble)
        cacheCount += 1
        keep.close()
      finally rowT.close()
      hits += 1; readTokens += bestLen
      bestLen
    else { misses += 1; 0 }

  // ---------- submit / plan / commit ----------

  private def findSlotById(id: String): Int =
    val it = slotsSeq.keySet().iterator()
    while it.hasNext do { val k = it.next(); if slotsSeq.get(k).id == id then return k }
    -1

  def submit(id: String, toksArr: Array[Int], maxNew: Int): Int =
    checkPoison()
    if findSlotById(id) >= 0 || pendingIds.contains(id) then throw new IllegalArgumentException("duplicate request id: " + id)
    var i = 0
    while i < toksArr.length do { if toksArr(i) >= vocab then throw new IllegalArgumentException(s"token ${toksArr(i)} outside vocabulary of size $vocab"); i += 1 }
    val promptT = if toksArr.isEmpty then null else Tensors.tensorOfInts(toksArr)
    var cachedLen = 0
    try
      if cap > 0 && toksArr.nonEmpty && maxNew > 0 then cachedLen = cacheLookup(promptT, toksArr.length)
    finally if promptT != null then promptT.close()
    lastMissLcp = 0; lastMissCachedLen = 0
    if cachedLen == 0 && cap > 0 && toksArr.nonEmpty then
      val pt = Tensors.tensorOfInts(toksArr)
      try
        var j = 0
        while j < cacheCount do
          val row = cacheBuf.select(0L, cacheRowIdx(j).toLong)
          val elen = Tensors.scalarLong(cacheMeta.select(0L, cacheRowIdx(j).toLong)).toInt
          val l = lcpTensor(pt, row, toksArr.length, elen)
          row.close()
          if l > lastMissLcp || (l == lastMissLcp && l > 0 && elen > lastMissCachedLen) then { lastMissLcp = l; lastMissCachedLen = elen }
          j += 1
      finally pt.close()
    val slot = nextSlot; nextSlot += 1
    slotsId.put(slot, id)
    val s = new SeqState(slot)
    slotsSeq.put(slot, s)
    appendTokens(s, toksArr)
    s.setFed(cachedLen)
    putIdx(s.meta, 3, maxNew.toDouble)
    putIdx(s.meta, 4, toksArr.length.toDouble)
    // enqueue waiting (Tensor ring); grow by reallocating if full-of-live (maxSeq bound enforced in plan)
    if waitingSize >= maxSeq then
      // waiting beyond maxSeq: grow buffer 2x (still a Tensor)
      val nb = Tensors.full(Array((waitBuf.size(0) * 2).toLong, 2L), -1.0, ScalarType.Long, null)
      val cp = nb.narrow(0, 0L, waitBuf.size(0))
      try cp.copy_(waitBuf) finally { cp.close(); waitBuf.close() }
      waitBuf = nb
    val widx = (waitTail.toLong % waitBuf.size(0)).toInt
    val wrow = waitBuf.select(0L, widx.toLong)
    try
      putIdx(wrow, 0, slot.toDouble)
      putIdx(wrow, 1, waitCtr.toDouble)
    finally wrow.close()
    waitTail += 1; waitCtr += 1
    cachedLen

  def submitWithCache(id: String, toks: Array[Int], maxNew: Int): Array[Long] =
    val c = submit(id, toks, maxNew); Array(c.toLong, lastMissLcp.toLong, lastMissCachedLen.toLong)

  private def dequeueWaiting(): Int =
    if waitHead >= waitTail then return -1
    val widx = (waitHead.toLong % waitBuf.size(0)).toInt
    val wrow = waitBuf.select(0L, widx.toLong)
    val slot = try Tensors.scalarLong(wrow.select(0L, 0L)).toInt finally wrow.close()
    waitHead += 1
    slot

  private def runningContains(slot: Int): Boolean =
    Tensors.toLongArray(runningSlots).contains(slot.toLong)

  private def runningAdd(slot: Int): Unit =
    // find first free running row via Tensor argmax of (1-flag) masked scan on CPU copy of flags only
    var r = 0; var placed = false
    while r < maxSeq && !placed do
      if Tensors.scalarLong(runningFlag.select(0L, r.toLong)) == 0L then
        putIdx(runningSlots, r, slot.toDouble)
        putIdx(runningFlag, r, 1.0)
        placed = true
      r += 1
    if !placed then throw new IllegalStateException("running batch full")

  private def runningRemove(slot: Int): Unit =
    val slotsArr = Tensors.toLongArray(runningSlots)
    var r = 0
    while r < slotsArr.length do
      if slotsArr(r) == slot.toLong then
        putIdx(runningSlots, r, -1.0)
        putIdx(runningFlag, r, 0.0)
      r += 1

  private def runningSlotList(): List[Int] =
    val arr = Tensors.toLongArray(runningSlots)
    val flags = Tensors.toLongArray(runningFlag)
    (arr zip flags).filter(_._2 != 0L).map(_._1.toInt).toList

  private def freeSeq(s: SeqState): Unit =
    runningRemove(s.slot)
    s.alive = false
    try s.tokens.close() catch case _: Throwable => ()
    try s.meta.close() catch case _: Throwable => ()
    slotsSeq.remove(s.slot); slotsId.remove(s.slot)

  private def disposePlan(): Unit =
    closeStr(planToks); closeStr(planLens); closeStr(planEmit); closeStr(planSlots)
    planToks = null; planLens = null; planEmit = null; planSlots = null; planB = 0; planActive = false

  def plan(): List[Feed] =
    checkPoison()
    if !planActive then
      while runningSize < maxSeq && waitingSize > 0 do
        val slot = dequeueWaiting()
        if slot >= 0 then runningAdd(slot)
      val rslots = runningSlotList()
      planB = rslots.size
      if planB == 0 then
        planToks = Tensors.zeros(Array(0L, budget.toLong), ScalarType.Long, null)
        planLens = Tensors.zeros(Array(0L), ScalarType.Long, null)
        planEmit = Tensors.zeros(Array(0L), ScalarType.Long, null)
        planSlots = Tensors.zeros(Array(0L), ScalarType.Long, null)
      else
        planToks = Tensors.zeros(Array(planB.toLong, budget.toLong), ScalarType.Long, null)
        planLens = Tensors.zeros(Array(planB.toLong), ScalarType.Long, null)
        planEmit = Tensors.zeros(Array(planB.toLong), ScalarType.Long, null)
        planSlots = Tensors.tensorOfLongs(rslots.map(_.toLong).toArray)
        var left = budget
        var b = 0
        while b < planB do
          val s = slotsSeq.get(rslots(b))
          val remain = max(0, s.len - s.fed)
          val take = min(left, remain)
          if take > 0 then
            val chunk = tokensSlice(s, s.fed, take)
            val dst = planToks.select(0L, b.toLong)
            try dst.narrow(0, 0L, take.toLong).copy_(chunk) finally { dst.close(); chunk.close() }
          putIdx(planLens, b, take.toDouble)
          val emit = if s.fed + take == s.len && s.emitted < s.maxNew && (take > 0 || s.len == 0) then 1.0 else 0.0
          putIdx(planEmit, b, emit.toDouble)
          left -= take
          b += 1
      planActive = true
    val lens = Tensors.toLongArray(planLens)
    val emits = Tensors.toLongArray(planEmit)
    val slots = Tensors.toLongArray(planSlots)
    (0 until planB).map { b =>
      val s = slotsSeq.get(slots(b).toInt)
      val row = planToks.select(0L, b.toLong)
      val chunk = try row.narrow(0, 0L, lens(b)).clone() finally row.close()
      Feed(s.id, chunk, emits(b) != 0L)
    }.toList

  def commit(next: Map[String, Int]): List[SchedEvent] =
    checkPoison()
    if !planActive then { poisoned = "commit without plan"; throw new IllegalStateException(poisoned) }
    try
      val events = new java.util.ArrayList[SchedEvent]()
      var p = 0
      while p < pendN do
        val row = pendBuf.select(0L, p.toLong)
        val tok = try Tensors.scalarLong(row.select(0L, 0L)) finally row.close()
        val finFlag = pendBuf.select(0L, p.toLong)
        val fin = try Tensors.scalarLong(finFlag.select(0L, 1L)) != 0L finally finFlag.close()
        events.add(SchedEvent(pendingIds.get(p), if tok < 0 then None else Some(tok.toInt), fin, if tok < 0 then Some("cancelled") else None))
        p += 1
      pendingIds.clear(); pendN = 0
      val lens = Tensors.toLongArray(planLens)
      val emits = Tensors.toLongArray(planEmit)
      val slots = Tensors.toLongArray(planSlots)
      var b = 0
      while b < planB do
        val s = slotsSeq.get(slots(b).toInt)
        if s == null || !runningContains(s.slot) then throw new IllegalStateException("planned sequence disappeared")
        s.setFed(s.fed + lens(b).toInt)
        if emits(b) != 0L then
          val nt = next.getOrElse(s.id, throw new IllegalStateException("missing next token for " + s.id))
          s.setEmitted(s.emitted + 1)
          val fin = stopSet.contains(nt) || s.emitted >= s.maxNew
          events.add(SchedEvent(s.id, Some(nt), fin, None))
          if fin then
            val pref = tokensPrefix(s, min(s.fed, s.len))
            try cacheInsert(pref, pref.size(0).toInt) finally pref.close()
            freeSeq(s)
          else appendToken(s, nt)
        b += 1
      disposePlan()
      val out = new Array[SchedEvent](events.size())
      events.toArray(out).toList
    catch
      case e: RuntimeException =>
        if poisoned.isEmpty then poisoned = e.getMessage
        disposePlan(); throw e

  def cancel(id: String): Boolean =
    checkPoison()
    var found: SeqState = null
    // waiting: scan Tensor ring
    var i = waitHead
    while i < waitTail do
      val widx = (i.toLong % waitBuf.size(0)).toInt
      val wrow = waitBuf.select(0L, widx.toLong)
      val slot = try Tensors.scalarLong(wrow.select(0L, 0L)).toInt finally wrow.close()
      val s = slotsSeq.get(slot)
      if s != null && s.id == id then
        found = s
        // remove from waiting ring by shifting Tensor rows
        var j = i
        while j < waitTail - 1 do
          val aRow = waitBuf.select(0L, (j.toLong % waitBuf.size(0)).toInt)
          val bRow = waitBuf.select(0L, ((j + 1).toLong % waitBuf.size(0)).toInt)
          try aRow.copy_(bRow) finally { aRow.close(); bRow.close() }
          j += 1
        waitTail -= 1; i = waitTail
      else i += 1
    if found == null then
      val slot = findSlotById(id)
      if slot >= 0 && runningContains(slot) then { found = slotsSeq.get(slot); }
    if found == null then throw new IllegalArgumentException("unknown request id: " + id)
    if found.fed > 0 then
      val pref = tokensPrefix(found, min(found.fed, found.len))
      try cacheInsert(pref, pref.size(0).toInt) finally pref.close()
    disposePlan()
    if pendN >= pendBuf.size(0) then
      val nb = Tensors.zeros(Array(pendBuf.size(0) * 2, 2L), ScalarType.Long, null)
      val cp = nb.narrow(0, 0L, pendBuf.size(0))
      try cp.copy_(pendBuf) finally { cp.close(); pendBuf.close() }
      pendBuf = nb
    val prow = pendBuf.select(0L, pendN.toLong)
    try
      putIdx(prow, 0, -1.0)
      putIdx(prow, 1, 1.0)
    finally prow.close()
    pendingIds.add(id); pendN += 1
    freeSeq(found)
    true

  def isEmpty: Boolean = waitingSize == 0 && runningSize == 0 && pendN == 0

  def statsJson: String =
    val o = new JSONObject()
    o.put("capacity", cap); o.put("entries", cacheCount)
    o.put("hits", hits); o.put("misses", misses); o.put("cached_tokens_read", readTokens)
    o.put("max_model_len", ctx); o.put("max_sequences", maxSeq)
    o.put("storage", "tensor")
    o.toString

  def setPrefixCapacity(c: Int): Unit =
    val nc = max(0, c)
    if nc != cap then
      closeStr(cacheBuf); closeStr(cacheMeta)
      cap = nc; cacheHead = 0; cacheCount = 0
      if cap > 0 then
        cacheBuf = Tensors.zeros(Array(cap.toLong, cacheMaxLen.toLong), ScalarType.Long, null)
        cacheMeta = Tensors.zeros(Array(cap.toLong), ScalarType.Long, null)
      else { cacheBuf = null; cacheMeta = null }

  def clearPrefix(): Unit =
    cacheHead = 0; cacheCount = 0
    if cacheMeta != null then { val f = Tensors.zeros(Array(cap.toLong), ScalarType.Long, null); try cacheMeta.copy_(f) finally f.close() }

  def close(): Unit =
    disposePlan()
    val seqs = new java.util.ArrayList[SeqState](slotsSeq.values())
    val it = seqs.iterator(); while it.hasNext do { val s = it.next(); try s.tokens.close() catch case _: Throwable => (); try s.meta.close() catch case _: Throwable => () }
    slotsSeq.clear(); slotsId.clear()
    closeStr(waitBuf); closeStr(runningSlots); closeStr(runningFlag); closeStr(stopT)
    closeStr(cacheBuf); closeStr(cacheMeta); closeStr(pendBuf)
    pendingIds.clear()

object Scheduler:
  def create(vocab: Int, stop: List[Int], ctx: Long, maxSeq: Int, budget: Int, cap: Int): Scheduler =
    if vocab <= 0 || maxSeq <= 0 || budget <= 0 then throw new IllegalArgumentException("max_sequences must be between 1 and i32::MAX - 1")
    new Scheduler(vocab, if stop == null then Nil else stop.filter(t => t >= 0 && t < vocab), max(0L, ctx), maxSeq, budget, max(0, cap))

  def stateless(): Scheduler = new Scheduler(1, Nil, 0, 1, 1, 0)

  /** Prefix-cache Tensor snapshot helpers (Tensor-in/Tensor-out twins of the
    * array APIs below, which delegate here). */
  def multimodalLcp(ta: Array[Int], ka: Array[Long], tb: Array[Int], kb: Array[Long]): Int =
    if ka.length % 3 != 0 || kb.length % 3 != 0 then throw new IllegalArgumentException("invalid image span keys")
    val a = Tensors.tensorOfInts(ta); val b = Tensors.tensorOfInts(tb)
    try multimodalLcp(a, Tensors.tensorOfLongs(ka), b, Tensors.tensorOfLongs(kb))
    finally { a.close(); b.close() }

  def multimodalLcp(ta: Tensor, ka: Tensor, tb: Tensor, kb: Tensor): Int =
    val n = min(ta.size(0), tb.size(0)).toInt
    var l = 0
    if n > 0 then
      val av = ta.narrow(0, 0L, n.toLong); val bv = tb.narrow(0, 0L, n.toLong)
      try
        val eq = torch.eq(av, bv)
        try
          val prod = torch.cumprod(eq.to(ScalarType.Long), 0L)
          try l = prod.sum().item_long().toInt finally prod.close()
        finally eq.close()
      finally { av.close(); bv.close() }
    def spans(k: Tensor): List[Array[Long]] =
      val rows = (k.numel() / 3).toInt
      val arr = Tensors.toLongArray(k)
      (0 until rows).map(i => Array(arr(3 * i), arr(3 * i + 1), arr(3 * i + 2))).filter(_(0) < l).toList
    val ak = spans(ka); val bk = spans(kb)
    if ak.isEmpty && bk.isEmpty then return l
    var ia = 0; var ib = 0
    while true do
      val a = if ia < ak.size then { val x = ak(ia); ia += 1; Some(x) } else None
      val b = if ib < bk.size then { val x = bk(ib); ib += 1; Some(x) } else None
      (a, b) match
        case (Some(x), Some(y)) => if !x.sameElements(y) then { l = min(l, min(x(0), y(0)).toInt); return l }; if x(0) + x(1) > l then { l = x(0).toInt; return l }
        case (Some(x), None) => l = min(l, x(0).toInt); return l
        case (None, Some(y)) => l = min(l, y(0).toInt); return l
        case (None, None) => return l
    l

  def trimSnapshots(posIn: Array[Long], maxKeep: Long): Array[Long] =
    if maxKeep <= 0 then return Array.emptyLongArray
    val t = Tensors.tensorOfLongs(posIn)
    try Tensors.toLongArray(trimSnapshots(t, maxKeep)) finally t.close()

  def trimSnapshots(posIn: Tensor, maxKeep: Long): Tensor =
    if maxKeep <= 0 then return Tensors.zeros(Array(0L), ScalarType.Long, null)
    val n = posIn.numel()
    if n <= maxKeep then return posIn.clone()
    if maxKeep == 1 then
      val last = posIn.select(0L, n - 1)
      try last.reshape(1L).clone() finally last.close()
    else
      val first = posIn.select(0L, 0L)
      val tail = posIn.narrow(0, n - (maxKeep - 1), maxKeep - 1)
      try
        val vf = first.reshape(1L)
        try Tensors.cat(Seq(vf, tail), 0L) finally vf.close()
      finally { first.close(); tail.close() }

  def selectPrefillCheckpoints(rawIn: Array[Long], cachedLen: Long, promptLen: Long): Array[Long] =
    if promptLen <= cachedLen + 2 then return Array.emptyLongArray
    val t = Tensors.tensorOfLongs(rawIn)
    try Tensors.toLongArray(selectPrefillCheckpoints(t, cachedLen, promptLen)) finally t.close()

  def selectPrefillCheckpoints(rawIn: Tensor, cachedLen: Long, promptLen: Long): Tensor =
    if promptLen <= cachedLen + 2 then return Tensors.zeros(Array(0L), ScalarType.Long, null)
    val minGap = if promptLen - cachedLen >= 1024 then 256L else 1L
    // candidates: filter (cachedLen < cp < promptLen), sort, unique — all Tensor.
    val mask = torch.gt(rawIn, new Scalar(cachedLen.toDouble)).logical_and(torch.lt(rawIn, new Scalar(promptLen.toDouble)))
    val filtered = try torch.masked_select(rawIn, mask) finally mask.close()
    val sortedT = torch.sort(filtered).get0(); filtered.close()
    val triple = torch.unique_consecutive(sortedT, true, false, new org.bytedeco.pytorch.LongOptional())
    val uniq = triple.get0().clone(); sortedT.close(); triple.close()
    val cands0 = Tensors.toLongArray(uniq); uniq.close()
    import scala.collection.mutable.ArrayBuffer
    var cands = cands0.toBuffer
    val firstSem = cands.headOption
    val lastSem = if cands.nonEmpty && promptLen - cands.last >= 4 then Some(cands.last) else None
    val periodicStart = firstSem.getOrElse(cachedLen)
    if promptLen - periodicStart >= 8192 then
      var pp = ((periodicStart / 4096) + 1) * 4096
      while pp + 1024 < promptLen do { if !cands.exists(c => abs(c - pp) < 1024) then cands += pp; pp += 4096 }
    cands = cands.sorted.distinct.toBuffer
    if cands.isEmpty then return Tensors.zeros(Array(0L), ScalarType.Long, null)
    val spaced = ArrayBuffer.empty[Long]
    for cp <- cands do
      val anchor = firstSem.contains(cp) || lastSem.contains(cp)
      if !(!anchor && promptLen - cachedLen >= 1024 && (cp - cachedLen < minGap || promptLen - cp < minGap)) then
        if spaced.isEmpty || anchor || cp - spaced.last >= minGap then spaced += cp
    val outv =
      if spaced.size > 5 then
        val res = ArrayBuffer.empty[Long]; val first = firstSem.getOrElse(spaced.head); val mid = spaced(spaced.size / 2); val tail = spaced.takeRight(3)
        res += first; if mid > first && mid < tail.head then res += mid; for t <- tail do if t > res.last then res += t; res.toList
      else spaced.toList
    Tensors.tensorOfLongs(outv.toArray)

  def validateOptions(maxSeq: Long, tokenBudget: Long, lookahead: Long, hasDflash: Boolean, maxDrafts: Long): Unit =
    if maxSeq == 0 || maxSeq >= Int.MaxValue then throw new IllegalArgumentException("max_sequences must be between 1 and i32::MAX - 1")
    if tokenBudget == 0 || tokenBudget > Int.MaxValue then throw new IllegalArgumentException("token_budget must be between 1 and i32::MAX")
    if hasDflash && (lookahead == 0 || lookahead > maxDrafts) then throw new IllegalArgumentException(s"DFlash2 max_drafts must be between 1 and $maxDrafts")
