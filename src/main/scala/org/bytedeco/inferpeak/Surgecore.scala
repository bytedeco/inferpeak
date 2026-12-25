package org.bytedeco.inferpeak

import org.bytedeco.pytorch.{Scalar, Tensor}
import org.bytedeco.pytorch.global.torch
import org.bytedeco.pytorch.global.torch.ScalarType

/** Surgecore replica, Tensor-first.
  *
  * Compute paths run on `org.bytedeco.pytorch.Tensor`:
  *  - `cdivTensor` / `pagesPerShardTensor` / `pageBytesTensor`: batched page
  *    math via floor_divide / remainder / where on int64 tensors (one kernel
  *    for many shards instead of a JVM loop per shard).
  *  - `putVarintBatch` / `varintLenTensor` / `nextI64Tensor`: zigzag varint
  *    over preallocated Byte tensors. A single varint is inherently serial,
  *    but batch callers share one buffer + length table and stay on-device.
  *  - `splitmixTensor` / `pageKeyTensor` / `chainTensor`: splitmix64 page-key
  *    chaining with bitwise ops; per-token fold is serial (each step seeds
  *    the next), pages are serial (page p+1 seeds from page p) — tensor form
  *    keeps tables resident and batches many chains per JNI crossing.
  *
  * Scalar/Array APIs remain as boundary compatibility and delegate to the
  * same math. Honest note: one tiny key is cheaper as a JVM loop; tensor
  * paths win for batch page-table / block-hash work.
  */
object Surgecore:
  private def sc(v: Long): Scalar = new Scalar(v)
  private def scd(v: Double): Scalar = new Scalar(v)

  def cdiv(a: Long, b: Long): Long = if b == 0 then 0L else Math.floorDiv(a + b - 1, b)

  /** Batched ceiling division: ceil(a/b) elementwise, b==0 -> 0. Caller closes result. */
  def cdivTensor(a: Tensor, b: Tensor): Tensor =
    val aa = a.to(ScalarType.Long); val bb = b.to(ScalarType.Long)
    try
      val num = aa.add(bb).sub(sc(1L))
      try
        val q = torch.floor_divide(num, bb)
        try
          val nz = torch.ne(bb, sc(0L))
          try torch.where(nz, q, sc(0L)) finally nz.close()
        finally q.close()
      finally num.close()
    finally { aa.close(); bb.close() }

  def kindFromCode(code: Int, w: Long): Int = code match
    case 0 | 1 | 2 => code
    case _ => -1

  def pagesPerShard(numPages: Int, dp: Int): Int =
    val d = if dp == 0 then 1 else dp
    if d <= 1 || numPages <= 0 || numPages % d != 0 then -1 else numPages / d

  /** Batched pages-per-shard: -1 where dp<=1, pages<=0 or not divisible. Caller closes result. */
  def pagesPerShardTensor(numPages: Tensor, dp: Tensor): Tensor =
    val np = numPages.to(ScalarType.Long); val d0 = dp.to(ScalarType.Long)
    try
      val one = torch.maximum(d0, Tensors.full(Array(1L), 1.0, ScalarType.Long, null))
      try
        val rem = torch.remainder(np, one)
        try
          val bad = rem.ne(sc(0L)).logical_or(one.le(sc(1L))).logical_or(np.le(sc(0L)))
          try
            val q = torch.floor_divide(np, one)
            try torch.where(bad, sc(-1L), q) finally q.close()
          finally bad.close()
        finally rem.close()
      finally one.close()
    finally { np.close(); d0.close() }

  // ---- zigzag varint over Byte tensors ----

  private def putVarintInto(buf: Tensor, v: Long): Int =
    var z = (v << 1) ^ (v >> 63)
    var n = 0
    var done = false
    while !done do
      var b = (z & 0x7f).toInt; z >>>= 7
      if z != 0 then b |= 0x80 else done = true
      Tensors.putIdx(buf, n.toLong, b.toDouble, ScalarType.Byte)
      n += 1
    n

  /** Encode one value to a fresh Byte tensor `[len]`. Caller closes. */
  def putVarintTensor(v: Long): Tensor =
    val buf = Tensors.zeros(Array(10L), ScalarType.Byte, null)
    val n = putVarintInto(buf, v)
    val out = buf.narrow(0, 0L, n.toLong).clone()
    buf.close(); out

  def putVarint(v: Long): Array[Byte] =
    val t = putVarintTensor(v)
    try Tensors.toByteArray(t) finally t.close()

  /** Batch-encode values into one preallocated Byte tensor.
    * Returns (buffer [n*capPer], lengths int64 [n]). Caller closes both. */
  def putVarintBatch(values: Tensor, capPer: Int = 10): (Tensor, Tensor) =
    val vals = values.to(ScalarType.Long)
    try
      val n = vals.numel().toInt
      val flat = vals.reshape(-1L)
      val buf = Tensors.zeros(Array(n.toLong * capPer.toLong), ScalarType.Byte, null)
      val lens = Tensors.zeros(Array(n.toLong), ScalarType.Long, null)
      var i = 0
      while i < n do
        val v = Tensors.scalarLong(flat.select(0L, i.toLong))
        val dst = buf.narrow(0, i.toLong * capPer.toLong, capPer.toLong)
        try
          val len = putVarintInto(dst, v)
          Tensors.putIdx(lens, i.toLong, len.toDouble, ScalarType.Long)
        finally dst.close()
        i += 1
      flat.close()
      (buf, lens)
    finally vals.close()

  def varintLen(v: Long): Int =
    var z = (v << 1) ^ (v >> 63); var n = 0; var done = false
    while !done do { z >>>= 7; n += 1; if z == 0 then done = true }
    n

  private def zigzagTensor(v: Tensor): Tensor =
    val sh = v.bitwise_right_shift(sc(63L))
    try
      val l = v.bitwise_left_shift(sc(1L))
      try l.bitwise_xor(sh) finally l.close()
    finally sh.close()

  /** Byte length of zigzag varint for each value, as int64 tensor (same shape). Caller closes. */
  def varintLenTensor(values: Tensor): Tensor =
    val v = values.to(ScalarType.Long)
    try
      val z = zigzagTensor(v)
      try
        var cur = z.clone()
        var acc = Tensors.full(Tensors.shapeOf(v), 1.0, ScalarType.Long, null)
        var i = 0
        while i < 9 do
          val shifted = cur.bitwise_right_shift(sc(7L)); cur.close(); cur = shifted
          val m = torch.ne(cur, sc(0L)).to(ScalarType.Long)
          try
            val na = acc.add(m); acc.close(); acc = na
          finally m.close()
          i += 1
        cur.close()
        acc
      finally z.close()
    finally v.close()

  final case class NextResult(value: Long, nextPos: Int)

  /** Decode one zigzag varint from a Byte tensor starting at `pos`. */
  def nextI64Tensor(buf: Tensor, pos: Int): NextResult =
    val len = buf.numel().toInt
    if pos < 0 || pos >= len then throw new IllegalArgumentException("truncated varint stream")
    val bytes = buf.to(ScalarType.Long)
    try
      val seg = bytes.narrow(0, pos.toLong, (len - pos).toLong)
      try
        val cont = seg.bitwise_and(sc(0x80L))
        try
          val stop = torch.eq(cont, sc(0L))
          try
            val first = torch.nonzero(stop)
            try
              if first.size(0) == 0 then
                if seg.numel() > 10 then throw new IllegalArgumentException("varint too long")
                throw new IllegalArgumentException("truncated varint stream")
              val n = Tensors.scalarLong(first.select(1L, 0L)).toInt + 1
              if n > 10 then throw new IllegalArgumentException("varint too long")
              var z = 0L
              var i = 0
              while i < n do
                val b = Tensors.scalarLong(seg.select(0L, i.toLong))
                z |= ((b & 0x7fL) << (7 * i))
                i += 1
              NextResult((z >>> 1) ^ -(z & 1), pos + n)
            finally first.close()
          finally stop.close()
        finally cont.close()
      finally seg.close()
    finally bytes.close()

  def nextI64(bytes: Array[Byte], pos: Int): NextResult =
    val t = Tensors.tensorOfBytes(bytes)
    try nextI64Tensor(t, pos) finally t.close()

  // ---- splitmix64 ----

  /** splitmix64 finalizer over an int64 tensor (elementwise, wrap-around). Caller closes result. */
  def splitmixTensor(x: Tensor): Tensor =
    val a = x.to(ScalarType.Long).add(sc(0x9e3779b97f4a7c15L))
    try
      val s1 = a.bitwise_right_shift(sc(30L))
      val x1 = a.bitwise_xor(s1); s1.close()
      val m1 = x1.mul(sc(0xbf58476d1ce4e5b9L)); x1.close()
      val s2 = m1.bitwise_right_shift(sc(27L))
      val x2 = m1.bitwise_xor(s2); s2.close()
      val m2 = x2.mul(sc(0x94d049bb133111ebL)); x2.close()
      val s3 = m2.bitwise_right_shift(sc(31L))
      try m2.bitwise_xor(s3) finally { s3.close(); m2.close() }
    finally a.close()

  private def splitmix(x: Long): Long =
    var z = x + 0x9e3779b97f4a7c15L
    z = (z ^ (z >>> 30)) * 0xbf58476d1ce4e5b9L
    z = (z ^ (z >>> 27)) * 0x94d049bb133111ebL
    z ^ (z >>> 31)

  def splitmixScalar(x: Long): Long = splitmix(x)

  /** Page key `[lo, hi]` as int64 tensor [2]. Caller closes. */
  def pageKeyTensor(plo: Long, phi: Long, toks: Tensor, elo: Long, ehi: Long): Tensor =
    val t = toks.to(ScalarType.Long).reshape(-1L)
    try
      var lo = splitmix(plo ^ 0xa24baed4963ee407L)
      var hi = splitmix(phi ^ 0x9fb21c651e98df25L)
      lo = splitmix(lo ^ elo); hi = splitmix(hi ^ ehi)
      val n = t.numel()
      lo = splitmix(lo ^ n); hi = splitmix(hi ^ n * 0x9e3779b97f4a7c15L)
      val arr = Tensors.toLongArray(t)
      var i = 0
      while i < arr.length do
        lo = splitmix(lo ^ (arr(i) & 0xffffffffL))
        hi = splitmix(hi ^ arr(i))
        i += 1
      if lo == 0L && hi == 0L then lo = 1L
      Tensors.tensorOfLongs(Array(lo, hi))
    finally t.close()

  def pageKey(plo: Long, phi: Long, toks: Array[Int], elo: Long, ehi: Long): Array[Long] =
    var lo = splitmix(plo ^ 0xa24baed4963ee407L); var hi = splitmix(phi ^ 0x9fb21c651e98df25L)
    lo = splitmix(lo ^ elo); hi = splitmix(hi ^ ehi)
    lo = splitmix(lo ^ toks.length.toLong); hi = splitmix(hi ^ toks.length.toLong * 0x9e3779b97f4a7c15L)
    for t <- toks do { lo = splitmix(lo ^ (t & 0xffffffffL)); hi = splitmix(hi ^ t.toLong) }
    if lo == 0 && hi == 0 then lo = 1
    Array(lo, hi)

  /** Chained page keys for a token tensor: [pages*2] int64. Remainder tokens dropped. Caller closes. */
  def chainTensor(toks: Tensor, pageSize: Int, elo: Long, ehi: Long): Tensor =
    val t = toks.to(ScalarType.Long).reshape(-1L)
    try
      if pageSize <= 0 then Tensors.zeros(Array(0L), ScalarType.Long, null)
      else
        val pages = t.numel() / pageSize.toLong
        val out = Tensors.zeros(Array(pages * 2L), ScalarType.Long, null)
        var plo = 0L; var phi = 0L; var p = 0L
        while p < pages do
          val page = t.narrow(0, p * pageSize.toLong, pageSize.toLong)
          try
            val k = pageKeyTensor(plo, phi, page, elo, ehi)
            try
              val d = out.narrow(0, p * 2L, 2L)
              try d.copy_(k) finally d.close()
              plo = Tensors.scalarLong(k.select(0L, 0L))
              phi = Tensors.scalarLong(k.select(0L, 1L))
            finally k.close()
          finally page.close()
          p += 1
        out
    finally t.close()

  def chain(toks: Array[Int], pageSize: Int, elo: Long, ehi: Long): Array[Long] =
    if pageSize <= 0 then Array.emptyLongArray
    else
      val t = Tensors.tensorOfInts(toks)
      try
        val ct = chainTensor(t, pageSize, elo, ehi)
        try Tensors.toLongArray(ct) finally ct.close()
      finally t.close()

  def recordVersion: Int = 5
  def recordMinVersion: Int = 4

  def pageBytes(hidden: Int, heads: Int, headDim: Int, layers: Int, bytesPerElem: Int): Long =
    try math.multiplyExact(math.multiplyExact(hidden.toLong, heads) * headDim, bytesPerElem) * 2 * layers
    catch case _: ArithmeticException => throw new IllegalArgumentException("kv page size overflow")

  /** Batched pageBytes = hidden*heads*headDim*bytesPerElem*2*layers (int64 wrap semantics). Caller closes. */
  def pageBytesTensor(hidden: Tensor, heads: Tensor, headDim: Tensor, layers: Tensor, bytesPerElem: Tensor): Tensor =
    val h = hidden.to(ScalarType.Long)
    try
      val hh = heads.to(ScalarType.Long)
      try
        val a1 = h.mul(hh)
        try
          val hd = headDim.to(ScalarType.Long)
          try
            val a2 = a1.mul(hd)
            try
              val be = bytesPerElem.to(ScalarType.Long)
              try
                val a3 = a2.mul(be)
                try
                  val ly = layers.to(ScalarType.Long)
                  try
                    val a4 = a3.mul(ly)
                    try a4.mul(sc(2L)) finally { ly.close(); a4.close() }
                  finally be.close()
                finally a3.close()
              finally a2.close()
            finally hd.close()
          finally a1.close()
      finally hh.close()
    finally h.close()
