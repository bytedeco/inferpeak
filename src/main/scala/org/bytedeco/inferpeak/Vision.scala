package org.bytedeco.inferpeak

import org.bytedeco.pytorch.{Device, Scalar, Tensor}
import org.bytedeco.pytorch.global.torch
import org.bytedeco.pytorch.global.torch.ScalarType

/** Vision replica, Tensor-first.
  *
  * - `fnv1a64BatchTensor`: FNV-1a over many byte rows at once — the hash
  *   state is a [rows] tensor folded column-by-column (serial in bytes,
  *   parallel across rows), instead of one JVM loop per row.
  * - `smartResizeTensor`: Qwen-VL smart_resize computed with float tensor
  *   ops (round / floor / ceil / sqrt / where); scalar `(Int,Int)` API kept
  *   as a boundary shim over it.
  * - `mropeAxisTensor`: per-pair axis ids [64] built with arange + where;
  *   `mropeAxisBitsTensor` packs them into [lo,hi] int64 via powers of 4.
  * - `PromptMultimodal` holds positions as an int64 Tensor [T,3] (temporal,
  *   height, width) built segment-by-segment with arange/repeat_interleave/
  *   tile + cat — no ArrayBuffer of per-token arrays. Array accessors remain
  *   only as host-boundary shims.
  * - Real image decoding (PNG/JPEG bytes -> RGB tensor) lives in Image.scala;
  *   base64/file loading stays a byte boundary producing Byte tensors.
  */
object Vision:
  val maxImageFileBytes: Long = 32L << 20
  val defaultMaxPixelsCap = 4194304

  def fnv1a64(bytes: Array[Byte]): Long =
    var h = 0xcbf29ce484222325L
    for b <- bytes do { h ^= (b & 0xffL); h *= 0x100000001b3L }
    h

  /** FNV-1a64 for each row of a Byte/Long tensor [rows, len]. Caller closes result [rows]. */
  def fnv1a64BatchTensor(rows: Tensor): Tensor =
    val b = rows.to(ScalarType.Long)
    try
      val n = b.size(0); val len = if b.dim() > 1 then b.size(1) else 0L
      var h = Tensors.tensorOfLongs(Array.fill(n.toInt)(0xcbf29ce484222325L))
      var i = 0L
      while i < len do
        val col = b.select(1L, i)
        try
          val x = h.bitwise_xor(col)
          try
            val nh = x.mul(new Scalar(0x100000001b3L)); x.close(); h.close(); h = nh
          finally {}
        finally col.close()
        i += 1
      h
    finally b.close()

  def fnv1a64Tensor(bytes: Tensor): Long =
    val flat = bytes.to(ScalarType.Long).reshape(-1L)
    val h = fnv1a64BatchTensor(flat.unsqueeze(0L))
    try Tensors.scalarLong(h.select(0L, 0L)) finally { h.close(); flat.close() }

  def decodeBase64(input: String): Array[Byte] =
    val out = new java.io.ByteArrayOutputStream()
    var buf = 0L; var bits = 0; var i = 0
    while i < input.length do
      val c = input.charAt(i); i += 1
      var v = -1; var skip = false; var bad = false
      if c >= 'A' && c <= 'Z' then v = c - 'A'
      else if c >= 'a' && c <= 'z' then v = c - 'a' + 26
      else if c >= '0' && c <= '9' then v = c - '0' + 52
      else if c == '+' || c == '-' then v = 62
      else if c == '/' || c == '_' then v = 63
      else if c == '=' || c == ' ' || c == '\n' || c == '\r' || c == '\t' then skip = true
      else bad = true
      if bad then throw new IllegalArgumentException(f"invalid base64 byte: 0x${c.toInt}%02x")
      if !skip then
        buf = (buf << 6) | v; bits += 6
        if bits >= 8 then { bits -= 8; out.write(((buf >> bits) & 0xff).toInt) }
    val r = out.toByteArray
    if r.length == 0 then throw new IllegalArgumentException("empty base64 image payload")
    r

  /** Base64 -> Byte tensor [len]. Caller closes. */
  def decodeBase64Tensor(input: String): Tensor = Tensors.tensorOfBytes(decodeBase64(input))

  /** smart_resize on tensors: input hw = [height, width] (any float/int tensor [2]).
    * Returns int64 [2] = [resizedH, resizedW]. Caller closes. */
  def smartResizeTensor(hw: Tensor, factor: Int, minPx: Int, maxPx: Int): Tensor =
    if factor <= 0 then throw new IllegalArgumentException("invalid image or factor dimensions")
    val f = hw.to(ScalarType.Float).reshape(-1L)
    try
      val h = f.select(0L, 0L)
      val w = f.select(0L, 1L)
      try
        val hiF = torch.maximum(h, w)
        val loF = torch.minimum(h, w)
        try
          val ratio = hiF.div(loF)
          hiF.close(); loF.close()
          try
            val rv = Tensors.scalarFloat(ratio)
            if rv > 200.0f then throw new IllegalArgumentException(f"image aspect ratio $rv%.1f exceeds 200:1 limit")
            val s0 = new Scalar(0.0)
            val valid = h.gt(s0).logical_and(w.gt(s0)); s0.close()
            try
              val vl = valid.to(ScalarType.Long)
              try if Tensors.scalarLong(vl) != 1L then throw new IllegalArgumentException("invalid image or factor dimensions")
              finally vl.close()
            finally valid.close()
            val ff = new Scalar(factor.toDouble)
            val hf = h.div(ff); val wf = w.div(ff)
            val one = new Scalar(1.0)
            val hb0 = hf.round().clamp_min(one).mul(ff); hf.close()
            val wb0 = wf.round().clamp_min(one).mul(ff); wf.close()
            val area0 = hb0.mul(wb0)
            val hwProd = h.mul(w)
            val betaMax = hwProd.div(new Scalar(maxPx.toDouble)).sqrt()
            val hbMax = h.div(betaMax).div(ff).floor().clamp_min(one).mul(ff)
            val wbMax = w.div(betaMax).div(ff).floor().clamp_min(one).mul(ff)
            val minT = Tensors.full(Array(1L), minPx.toDouble, ScalarType.Float, null)
            val betaMin0 = minT.div(hwProd)
            val betaMin = betaMin0.sqrt(); betaMin0.close(); hwProd.close(); minT.close()
            val hbMin = h.div(ff).mul(betaMin).ceil().clamp_min(one).mul(ff)
            val wbMin = w.div(ff).mul(betaMin).ceil().clamp_min(one).mul(ff)
            one.close(); ff.close(); betaMax.close(); betaMin.close()
            val tooBig = area0.gt(new Scalar(maxPx.toDouble))
            val tooSmall = area0.lt(new Scalar(minPx.toDouble))
            val hb1 = torch.where(tooSmall, hbMin, hb0)
            val wb1 = torch.where(tooSmall, wbMin, wb0)
            val hb = torch.where(tooBig, hbMax, hb1)
            val wb = torch.where(tooBig, wbMax, wb1)
            hbMax.close(); wbMax.close(); hbMin.close(); wbMin.close()
            hb0.close(); wb0.close(); area0.close(); tooBig.close(); tooSmall.close(); hb1.close(); wb1.close()
            try Tensors.tensorOfLongs(Array(hb.item_float().toLong, wb.item_float().toLong))
            finally { hb.close(); wb.close() }
          finally ratio.close()
      finally { h.close(); w.close() }
    finally f.close()

  def smartResize(height: Int, width: Int, factor: Int, minPx: Int, maxPx: Int): (Int, Int) =
    if height <= 0 || width <= 0 || factor <= 0 then throw new IllegalArgumentException("invalid image or factor dimensions")
    val hw = Tensors.tensorOfLongs(Array(height.toLong, width.toLong))
    try
      val out = smartResizeTensor(hw, factor, minPx, maxPx)
      try (Tensors.scalarLong(out.select(0L, 0L)).toInt, Tensors.scalarLong(out.select(0L, 1L)).toInt)
      finally out.close()
    finally hw.close()

  /** Per-pair mRoPE axis ids [64] (values 0/1/2) as int64 tensor. Caller closes. */
  def mropeAxisTensor(section: Array[Int], interleaved: Boolean, pairs: Int): Tensor =
    if section.length < 3 then throw new IllegalArgumentException("mrope section needs 3")
    val n = math.max(0, math.min(64, pairs))
    val idx = Tensors.arangeLong(64L)
    try
      val axes = Tensors.zeros(Array(64L), ScalarType.Long, null)
      try
        if interleaved then
          // dim1 at idx%3==1 while idx < min(section(1)*3, n); dim2 at idx%3==2 likewise
          val inN = idx.lt(new Scalar(n.toDouble))
          val mod = torch.remainder(idx, new Scalar(3L))
          try
            val c1 = mod.eq(new Scalar(1L)).logical_and(inN).logical_and(idx.lt(new Scalar(math.min(math.max(0, section(1)) * 3, n).toDouble)))
            val c2 = mod.eq(new Scalar(2L)).logical_and(inN).logical_and(idx.lt(new Scalar(math.min(math.max(0, section(2)) * 3, n).toDouble)))
            try
              val a1 = torch.where(c1, new Scalar(1L), axes)
              val a2 = torch.where(c2, new Scalar(2L), a1); a1.close()
              a2
            finally { c1.close(); c2.close() }
          finally mod.close()
        else
          val s0 = math.min(math.max(0, section(0)), n)
          val s1e = math.min(s0 + math.max(0, section(1)), n)
          val s2e = math.min(s1e + math.max(0, section(2)), n)
          val c1 = idx.ge(new Scalar(s0.toDouble)).logical_and(idx.lt(new Scalar(s1e.toDouble)))
          val c2 = idx.ge(new Scalar(s1e.toDouble)).logical_and(idx.lt(new Scalar(s2e.toDouble)))
          try
            val a1 = torch.where(c1, new Scalar(1L), axes)
            val a2 = torch.where(c2, new Scalar(2L), a1); a1.close()
            a2
          finally { c1.close(); c2.close() }
      finally axes.close()
    finally idx.close()

  /** Packed axis bits [lo, hi] int64 tensor: 2 bits per pair, pairs 0..31 in lo. Caller closes. */
  def mropeAxisBitsTensor(section: Array[Int], interleaved: Boolean, pairs: Int): Tensor =
    val n = math.max(0, math.min(64, pairs))
    val axes = mropeAxisTensor(section, interleaved, pairs)
    try
      val loIdx = Tensors.arangeLong(math.min(n, 32).toLong)
      val hiIdx = Tensors.arangeLong(math.max(0, n - 32).toLong)
      try
        def pack(part: Tensor, idxs: Tensor): Tensor =
          val p = torch.pow(idxs.to(ScalarType.Float), new Scalar(4.0))
          try
            val pf = part.to(ScalarType.Float).mul(p); p.close()
            val s = pf.sum().to(ScalarType.Long); pf.close(); s
          finally {}
        val loPart = axes.narrow(0, 0L, math.min(n, 32).toLong)
        val lo = pack(loPart, loIdx); loPart.close(); loIdx.close()
        val hi =
          if n > 32 then
            val hiPart = axes.narrow(0, 32L, (n - 32).toLong)
            try pack(hiPart, hiIdx) finally { hiPart.close(); hiIdx.close() }
          else { hiIdx.close(); Tensors.full(Array(1L), 0.0, ScalarType.Long, null) }
        try
          val out = Tensors.zeros(Array(2L), ScalarType.Long, null)
          val d0 = out.narrow(0, 0L, 1L); try d0.copy_(lo.reshape(-1L)) finally d0.close()
          val d1 = out.narrow(0, 1L, 1L); try d1.copy_(hi.reshape(-1L)) finally d1.close()
          out
        finally { lo.close(); hi.close() }
      finally {}
    finally axes.close()

  def mropeAxisBits(section: Array[Int], interleaved: Boolean, pairs: Int): Array[Long] =
    val t = mropeAxisBitsTensor(section, interleaved, pairs)
    try Tensors.toLongArray(t) finally t.close()

final case class ImageSpan(start: Int, nTokens: Int, gridThw: Array[Int]):
  def end: Int = start + nTokens
  def key: Array[Long] = Array(start.toLong, nTokens.toLong, Vision.fnv1a64(gridThw.map(_.toByte)))
  def gridThwTensor: Tensor = Tensors.tensorOfInts(gridThw)
  /** [start, nTokens, fnv1a64(gridThw bytes)]. Caller closes. */
  def keyTensor: Tensor =
    val g = gridThwTensor
    try
      val gb = g.to(ScalarType.Byte)
      try
        val h = Vision.fnv1a64BatchTensor(gb.unsqueeze(0L))
        try
          val out = Tensors.tensorOfLongs(Array(start.toLong, nTokens.toLong, 0L))
          val d = out.narrow(0, 2L, 1L)
          try
            val hr = h.reshape(-1L)
            try d.copy_(hr) finally hr.close()
          finally d.close()
          out
        finally h.close()
      finally gb.close()
    finally g.close()

/** Multimodal prompt positions, Tensor-first: `positions` is int64 [T,3]
  * (temporal, height, width) on CPU; move with `toDevice` for attention.
  * Caller owns `positions`/`axisBits` tensors and must close via `close()`. */
final class PromptMultimodal(val positions: Tensor, val ropeDelta: Int, val axisBits: Tensor, val spans: Array[ImageSpan]):
  def isEmpty: Boolean = spans.length == 0
  def positionCount: Int = if positions == null then 0 else positions.size(0).toInt
  def keysTensor: Tensor =
    if spans.isEmpty then Tensors.zeros(Array(0L), ScalarType.Long, null)
    else
      val parts = spans.map(_.keyTensor)
      try Tensors.cat(parts.toSeq, 0L) finally parts.foreach(_.close())
  def keys: Array[Long] =
    val t = keysTensor
    try Tensors.toLongArray(t) finally t.close()
  /** Host-boundary shim: materializes [T,3] as nested arrays. Prefer tensor access. */
  def positionsArray: Array[Array[Int]] =
    val flat = Tensors.toIntArray(positions)
    Array.tabulate(positionCount)(i => Array(flat(i * 3), flat(i * 3 + 1), flat(i * 3 + 2)))
  def embedAt(i: Int): Tensor = positions.select(0L, i.toLong).clone()
  def mropeAt(i: Int): Tensor = embedAt(i)
  def chunkNeedsMrope(from: Int, to: Int): Boolean = spans.exists(s => s.start < to && s.end > from)
  /** Positions tensor [len,3] for rows [from,to). Caller closes. */
  def chunkMropeTensor(from: Int, to: Int): Tensor =
    val f = math.max(0, from); val t = math.min(positionCount, to)
    if t <= f then Tensors.zeros(Array(0L, 3L), ScalarType.Long, positions.device())
    else positions.narrow(0, f.toLong, (t - f).toLong).clone()
  def chunkMropeFlat(from: Int, to: Int): Array[Int] =
    val t = chunkMropeTensor(from, to)
    try Tensors.toIntArray(t) finally t.close()
  def close(): Unit =
    if positions != null then try positions.close() catch case _: Throwable => ()
    if axisBits != null then try axisBits.close() catch case _: Throwable => ()

object PromptMultimodal:
  def build(promptLen: Int, spansIn: Array[ImageSpan], mergeSize: Int, section: Array[Int], interleaved: Boolean, rotaryPairs: Int): PromptMultimodal =
    buildStatic(promptLen, spansIn, mergeSize, Vision.mropeAxisBitsTensor(section, interleaved, rotaryPairs))

  /** Build from a precomputed axis-bits tensor [2] (ownership transferred).
    * Positions are computed host-side into a Long array and materialized as
    * one int64 tensor: the previous arange/repeat_interleave/stack/cat chain
    * silently produced BF16 positions on this JavaCPP build (default-dtype
    * pollution), corrupting every mRoPE angle downstream. */
  def buildStatic(promptLen: Int, spansIn: Array[ImageSpan], mergeSize: Int, axis: Tensor): PromptMultimodal =
    if spansIn.length == 0 then
      PromptMultimodal(Tensors.zeros(Array(0L, 3L), ScalarType.Long, null), 0, axis, spansIn)
    else
      val spans = spansIn.sortBy(_.start)
      val merge = math.max(1, mergeSize)
      val pos = new Array[Long](promptLen * 3)
      var st = 0; var cur = 0L
      def textSeg(len: Int): Unit =
        var k = 0
        while k < len do
          val v = cur + k; val o = (st + k) * 3
          pos(o) = v; pos(o + 1) = v; pos(o + 2) = v
          k += 1
        cur += len; st += len
      for sp <- spans do
        textSeg(math.max(0, sp.start - st))
        val lt = math.max(1, sp.gridThw(0)); val lh = math.max(1, sp.gridThw(1) / merge); val lw = math.max(1, sp.gridThw(2) / merge)
        var f = 0
        while f < lt do
          var h = 0
          while h < lh do
            var w = 0
            while w < lw do
              val o = (st + (f * lh + h) * lw + w) * 3
              pos(o) = cur + f; pos(o + 1) = cur + h; pos(o + 2) = cur + w
              w += 1
            h += 1
          f += 1
        cur += math.max(lt, math.max(lh, lw)); st = sp.start + sp.nTokens
      if st < promptLen then textSeg(promptLen - st)
      val posT = Tensors.tensorOfLongs(pos).reshape(promptLen.toLong, 3L)
      PromptMultimodal(posT, (cur - promptLen.toLong).toInt, axis, spans)

/** [lt*lh*lw, 3] int64 grid: (cur+t, cur+h, cur+w). Caller closes. */
  def gridSegment(cur: Long, lt: Long, lh: Long, lw: Long): Tensor =
    val tIdx = Tensors.arangeLong(lt)
    try
      val tRep = tIdx.repeat_interleave(lh * lw)
      try
        val hBase = Tensors.arangeLong(lh)
        try
          val hRep1 = hBase.repeat_interleave(lw)
          val hRep = hRep1.repeat(lt); hRep1.close(); hBase.close()
          try
            val wBase = Tensors.arangeLong(lw)
            try
              val wRep = wBase.repeat(lh * lt); wBase.close()
              try
                val off = new Scalar(cur.toDouble)
                val tt = tRep.add(off); val hh = hRep.add(off); val ww = wRep.add(off)
                tRep.close(); 
                try
                  val out = Tensors.stack(Seq(tt, hh, ww), 1L)
                  tt.close(); hh.close(); ww.close(); out
                finally { hRep.close(); wRep.close() }
              finally {}
            finally {}
        finally {}
      finally tRep.close()
    finally tIdx.close()

enum ImageInput:
  case Base64(data: String)
  case DataUrl(url: String)
  case FilePath(path: String)
  def loadBytes: Array[Byte] = this match
    case ImageInput.Base64(s) => Vision.decodeBase64(s)
    case ImageInput.DataUrl(u) =>
      val idx = u.indexOf(',')
      if idx < 0 then throw new IllegalArgumentException("malformed data: image URL (missing comma separator)")
      Vision.decodeBase64(u.substring(idx + 1))
    case ImageInput.FilePath(p) =>
      val path = p.stripPrefix("file://")
      val meta = java.nio.file.Files.readAttributes(java.nio.file.Path.of(path), classOf[java.nio.file.attribute.BasicFileAttributes])
      if !meta.isRegularFile then throw new IllegalArgumentException(s"image path is not a regular file: $path")
      if meta.size() > Vision.maxImageFileBytes then throw new IllegalArgumentException(s"image file exceeds 32 MiB limit: $path")
      val b = java.nio.file.Files.readAllBytes(java.nio.file.Path.of(path))
      if b.length == 0 then throw new IllegalArgumentException("empty image bytes")
      b
  /** Byte tensor [len] (32MiB guards applied). Caller closes. */
  def loadBytesTensor: Tensor = Tensors.tensorOfBytes(loadBytes)
