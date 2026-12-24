package org.bytedeco.inferpeak

import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Path}
import java.util.{ArrayDeque, HashMap}
import scala.collection.mutable.ArrayBuffer
import org.json.{JSONArray, JSONObject}
import org.bytedeco.pytorch.Tensor
import org.bytedeco.pytorch.global.torch

/** Pure-Scala replica of Rust `checkpoint.rs`: parses safetensors shards
  * (header JSON + raw offsets), dense F16/BF16/F32 rows, affine U32 packed
  * rows (scales/biases tensors) and native MX/NV rows, expert SLRU caching,
  * shared-projection byte accounting, eos ids and config summary. */
final class Checkpoint private (
    val config: JSONObject,
    private val shardBytes: Array[Array[Byte]],
    private val entries: ArrayBuffer[Checkpoint.Entry],
    private val index: HashMap[String, Int],
    private val names: ArrayBuffer[String],
    val eosIdsList: List[Int],
    private val fastTensors: java.util.Map[String, Tensor] = null
):
  private def entry(name: String): Checkpoint.Entry =
    val iObj: java.lang.Integer = index.get(name)
    if iObj == null then throw new IllegalArgumentException(s"missing tensor $name")
    entries(iObj.intValue())
  private def slice(l: Checkpoint.Loc): Array[Byte] =
    java.util.Arrays.copyOfRange(shardBytes(l.shard), l.start.toInt, l.end.toInt)
  private def loc(e: Checkpoint.Entry) = Checkpoint.Loc(e.shard, e.start, e.end)
  private def data(e: Checkpoint.Entry): Array[Byte] = slice(loc(e))

  def has(name: String): Boolean = index.containsKey(name)
  def tensorNames: List[String] = names.toList
  def tensorsJson: String =
    val a = new JSONArray()
    for n <- names do
      val e = entry(n); val row = new JSONArray(); row.put(n); row.put(e.dtype)
      val sh = new JSONArray(); for v <- e.shape do sh.put(v)
      row.put(sh); a.put(row)
    a.toString
  def configJson: String = config.toString
  def textConfig: JSONObject =
    if config.has("text_config") && config.get("text_config").isInstanceOf[JSONObject] then config.getJSONObject("text_config") else config
  def textJson: String = textConfig.toString
  def eosJson: String = { val a = new JSONArray(); eosIdsList.foreach(a.put(_)); a.toString }
  def shape(name: String): Array[Long] = entry(name).shape.clone()
  def shapeJson(name: String): String = { val a = new JSONArray(); shape(name).foreach(a.put(_)); a.toString }
  def isEos(t: Int): Boolean = eosIdsList.contains(t)

  def summary: String =
    val cfg = textConfig
    val q = config.optJSONObject("quantization")
    val bits = if q != null && q.has("bits") then String.valueOf(q.get("bits")) else "null"
    val grp = if q != null && q.has("group_size") then String.valueOf(q.get("group_size")) else "null"
    s"model_type=${config.optString("model_type", "unknown")} text=${cfg.optString("model_type", "unknown")} layers=${cfg.opt("num_hidden_layers")} width=${cfg.opt("hidden_size")} shards=${shardBytes.length} tensors=${entries.size} bits=$bits group=$grp"

  // ----- quant spec / matrix views -----
  private def findObj(t: JSONObject, base: String): JSONObject =
    if t == null then null
    else
      val cand = Array(base, if base.startsWith("language_model.") then base.substring(15) else "language_model." + base)
      var found: JSONObject = null; var i = 0
      while i < cand.length && found == null do
        if t.has(cand(i)) && t.get(cand(i)).isInstanceOf[JSONObject] then found = t.getJSONObject(cand(i))
        i += 1
      found
  private def quantSpec(base: String): (JSONObject, JSONObject) =
    var defo: JSONObject = if config.has("quantization") then config.optJSONObject("quantization") else config.optJSONObject("quantization_config")
    if defo == null then defo = new JSONObject()
    var spec = findObj(defo, base)
    if spec == null && config.has("quantization_config") then spec = findObj(config.getJSONObject("quantization_config"), base)
    if spec == null then spec = defo
    (defo, spec)
  private def specStr(defo: JSONObject, spec: JSONObject, key: String): String =
    if spec.has(key) && !spec.isNull(key) then spec.getString(key)
    else if defo.has(key) && !defo.isNull(key) then defo.getString(key) else null

  private final class MatrixView:
    var rows = 0; var width = 0; var count = 1; var dtype = ""; var tname = ""
    var dataLoc: Checkpoint.Loc = null
    var bits = 0; var group = 0; var affineDtype = ""
    var scalesLoc: Checkpoint.Loc = null; var biasesLoc: Checkpoint.Loc = null
    var nativeFmt: QuantFormat = null; var nativeScales: Checkpoint.Loc = null; var nativeTs = 1f
    var hasAffine = false; var hasNative = false

  private def matrixEntry(t: Checkpoint.Entry, base: String, expert: Integer): MatrixView =
    var count = 1; var index = 0; var rows = 0L; var cols = 0L
    if t.shape.length == 2 && expert == null then { count = 1; rows = t.shape(0); cols = t.shape(1) }
    else if t.shape.length == 3 && expert != null && expert >= 0 && expert < t.shape(0) then
      { count = t.shape(0).toInt; index = expert; rows = t.shape(1); cols = t.shape(2) }
    else throw new IllegalArgumentException(s"$base: invalid shape ${t.shape.mkString("[", ",", "]")} for expert $expert")
    if rows <= 0 || cols <= 0 || cols > 1048576 then throw new IllegalArgumentException(s"invalid matrix size for $base")
    val m = new MatrixView(); m.rows = rows.toInt; m.width = cols.toInt; m.dtype = t.dtype; m.tname = base + ".weight"
    val len = t.end - t.start; val sz = len / count
    m.dataLoc = Checkpoint.Loc(t.shard, t.start + index * sz, t.start + (index + 1) * sz); m.count = count
    if t.dtype == "F16" || t.dtype == "BF16" || t.dtype == "F32" then return m
    if t.dtype == "U32" || t.dtype == "U8" then
      val nv = tryNative(base, t, cols.toInt)
      if nv != null then return nv
    if t.dtype != "U32" then throw new IllegalArgumentException(s"unsupported weight dtype ${t.dtype} for $base")
    val ds = quantSpec(base); val defo = ds._1; val spec = ds._2
    val bits = if spec.has("bits") then spec.getInt("bits") else defo.optInt("bits", 0)
    val group = if spec.has("group_size") then spec.getInt("group_size") else defo.optInt("group_size", 0)
    val mode = specStr(defo, spec, "mode")
    if !Set(2, 3, 4, 5, 6, 8).contains(bits) || !Set(32, 64, 128).contains(group) || (mode != null && mode != "affine") || ((cols * 32) % (bits.toLong * group) != 0) then
      throw new IllegalArgumentException(s"unsupported quantization or packed width for $base: bits=$bits, group=$group, mode=$mode")
    val se = entry(base + ".scales"); val be = entry(base + ".biases")
    val exp = t.shape.clone(); exp(exp.length - 1) = cols * 32 / bits / group
    if !java.util.Arrays.equals(se.shape, exp) || !java.util.Arrays.equals(be.shape, exp) || se.dtype != be.dtype || !Set("F16", "BF16", "F32").contains(se.dtype) then
      throw new IllegalArgumentException(s"invalid scales/biases for $base")
    m.width = (cols * 32 / bits).toInt; m.bits = bits; m.group = group; m.affineDtype = se.dtype
    m.scalesLoc = loc(se); m.biasesLoc = loc(be); m.hasAffine = true; m

  private def tryNative(base: String, t: Checkpoint.Entry, rawCols: Int): MatrixView =
    val ds = quantSpec(base); val mode = specStr(ds._1, ds._2, "mode")
    if mode == null then return null
    val fmt: QuantFormat = mode match
      case "nvfp4" => QuantFormat.NVFP4
      case "mxfp4" => QuantFormat.MXFP4
      case "mxfp8" => QuantFormat.MXFP8
      case _ => return null
    val bpe = if t.dtype == "U32" then 4 else if t.dtype == "U8" then 1 else 0
    if bpe == 0 then return null
    val cols = if fmt == QuantFormat.MXFP8 then rawCols * bpe else rawCols * bpe * 2
    val se = entry(base + ".scales"); val group = if fmt == QuantFormat.NVFP4 then 16 else 32
    val exp = t.shape.clone(); exp(exp.length - 1) = cols / group
    if !java.util.Arrays.equals(se.shape, exp) || se.dtype != "U8" then throw new IllegalArgumentException(s"invalid $mode scales for $base")
    var ts = 1f
    if fmt == QuantFormat.NVFP4 then
      for suf <- Array("tensor_scale", "weight_scale_2", "global_scale") do
        try
          val e = entry(base + "." + suf); val v = Checkpoint.floatsOf(e.dtype, data(e))
          if v.length > 0 && v(0) > 0 && java.lang.Float.isFinite(v(0)) then ts = v(0)
        catch case _: Throwable => ()
    val m = new MatrixView(); m.rows = t.shape(0).toInt; m.width = cols; m.dtype = t.dtype; m.tname = base + ".weight"
    m.dataLoc = loc(t); m.hasNative = true; m.nativeFmt = fmt; m.nativeScales = loc(se); m.nativeTs = ts; m

  private def rowBytes(bytes: Array[Byte], rows: Int, row: Int): Array[Byte] =
    val per = bytes.length / rows; java.util.Arrays.copyOfRange(bytes, row * per, (row + 1) * per)

  private def rowArray(m: MatrixView, base: String, row: Int): Array[Float] =
    if row < 0 || row >= m.rows then throw new IllegalArgumentException(s"row $row out of range for $base")
    if m.hasNative then
      val fmt = m.nativeFmt
      val scales = rowBytes(slice(m.nativeScales), m.rows, row)
      val raw: Array[Byte] = rowBytes(slice(m.dataLoc), m.rows, row)
      val qm = QuantMatrix.fromRawPlanes(fmt, 1, m.width, raw, scales, m.nativeTs)
      return qm.dequantizeArray()
    val bytes = rowBytes(slice(m.dataLoc), m.rows, row)
    val out: Array[Float] =
      if m.hasAffine then
        val bits = m.bits; val group = m.group
        if bits == 4 && group == 64 && m.affineDtype == "BF16" && m.width % 64 == 0 then
          val sb = rowBytes(slice(m.scalesLoc), m.rows, row); val bb = rowBytes(slice(m.biasesLoc), m.rows, row)
          val o = new Array[Float](m.width); var g = 0
          while g < m.width / 64 do
            val s = Codecs.bf16ToF32(Checkpoint.le16(sb, 2 * g)); val bias = Codecs.bf16ToF32(Checkpoint.le16(bb, 2 * g))
            if !java.lang.Float.isFinite(s) || !java.lang.Float.isFinite(bias) || !java.lang.Float.isFinite(15f * s + bias) then throw new IllegalArgumentException("non-finite checkpoint values")
            var j = 0; while j < 64 do { val by = bytes(g * 32 + j / 2) & 255; o(g * 64 + j) = (by & 15) * s + bias; o(g * 64 + j + 1) = ((by >>> 4) & 15) * s + bias; j += 2 }
            g += 1
          o
        else if bits == 8 && group == 64 && m.affineDtype == "BF16" && m.width % 64 == 0 then
          val sb = rowBytes(slice(m.scalesLoc), m.rows, row); val bb = rowBytes(slice(m.biasesLoc), m.rows, row)
          val o = new Array[Float](m.width); var g = 0
          while g < m.width / 64 do
            val s = Codecs.bf16ToF32(Checkpoint.le16(sb, 2 * g)); val bias = Codecs.bf16ToF32(Checkpoint.le16(bb, 2 * g))
            if !java.lang.Float.isFinite(s) || !java.lang.Float.isFinite(bias) || !java.lang.Float.isFinite(255f * s + bias) then throw new IllegalArgumentException("non-finite checkpoint values")
            var j = 0; while j < 64 do { o(g * 64 + j) = (bytes(g * 64 + j) & 255) * s + bias; j += 1 }
            g += 1
          o
        else
          val scales = Checkpoint.floatsOf(m.affineDtype, rowBytes(slice(m.scalesLoc), m.rows, row))
          val biases = Checkpoint.floatsOf(m.affineDtype, rowBytes(slice(m.biasesLoc), m.rows, row))
          val o = new Array[Float](m.width); val mask = (1 << bits) - 1; var i = 0
          while i < m.width do
            val bit = i * bits; val pos = bit / 8
            val pair = (bytes(pos) & 255) | ((if pos + 1 < bytes.length then bytes(pos + 1) & 255 else 0) << 8)
            val code = (pair >>> (bit % 8)) & mask
            o(i) = code * scales(i / group) + biases(i / group); i += 1
          o
      else Checkpoint.floatsOf(m.dtype, bytes)
    for v <- out do if !java.lang.Float.isFinite(v) then throw new IllegalArgumentException("non-finite checkpoint value")
    out

  def matrixDims(base: String, expert: Int): (Int, Int) =
    val m = matrixEntry(entry(base + ".weight"), base, if expert < 0 then null else Integer.valueOf(expert))
    (m.rows, m.width)
  /** Materialize a whole weight matrix as a dense F32 Tensor [rows, width].
    * Dense F16/BF16/F32 takes the fast-safetensors tensor (zero-copy mmap
    * view + dtype cast); affine/native quantized matrices are dequantized
    * once at the packed-byte boundary into a real tensor. */
  def matrixTensor(base: String, expert: Int): Tensor =
    val m = matrixEntry(entry(base + ".weight"), base, if expert < 0 then null else Integer.valueOf(expert))
    matrixTensorOf(m, expert)
  private def matrixTensorOf(m: MatrixView, expert: Int): Tensor =
    if !m.hasAffine && !m.hasNative then
      val ft = if fastTensors != null then fastTensors.get(m.tname) else null
      if ft != null then
        val sel = if expert >= 0 && ft.dim() == 3 then ft.select(0L, expert.toLong) else ft
        try
          val f = sel.to(torch.ScalarType.Float)
          try f.reshape(m.rows.toLong, m.width.toLong) finally if f ne sel then f.close()
        finally if sel ne ft then sel.close()
      else
        val t = Checkpoint.tensorOf(m.dtype, slice(m.dataLoc))
        try t.reshape(m.rows.toLong, m.width.toLong) finally t.close()
    else
      val all = new Array[Float](m.rows * m.width); var r = 0
      while r < m.rows do { System.arraycopy(rowArray(m, m.tname.stripSuffix(".weight"), r), 0, all, r * m.width, m.width); r += 1 }
      val t = Tensors.tensorOfFloats(all)
      try t.reshape(m.rows.toLong, m.width.toLong) finally t.close()
  def row(base: String, r: Int): Tensor =
    val w = matrixTensor(base, -1)
    try
      if r < 0 || r >= w.size(0) then throw new IllegalArgumentException(s"row $r out of range for $base")
      val n = w.narrow(0L, r.toLong, 1L)
      try { val v = n.reshape(-1L); try v.clone() finally v.close() } finally n.close()
    finally w.close()

  private var sharedBudget = 0L; private var sharedUsed0 = 0L
  private val cachedProj = new HashMap[String, Long]()
  def setSharedCacheBytes(b: Long): Unit = { if sharedUsed0 != 0 then cachedProj.clear(); sharedBudget = math.max(0, b); sharedUsed0 = 0 }
  def sharedCacheBytes: Long = sharedUsed0
  private def rebuildShared(): Unit = { var s = 0L; for v <- cachedProj.values().toArray(new Array[java.lang.Long](0)) do s += v.longValue(); sharedUsed0 = s }

  private def linearOf(base: String, x: Tensor): Tensor =
    val t = entry(base + ".weight"); val m = matrixEntry(t, base, null)
    if x == null || x.numel() != m.width.toLong && x.dim() < 2 then throw new IllegalArgumentException(s"$base: expected width ${m.width}, got ${if x == null then 0 else x.numel()}")
    if x.dim() >= 2 && x.size(1) != m.width.toLong then throw new IllegalArgumentException(s"$base: expected width ${m.width}, got ${x.size(1)}")
    val w = matrixTensorOf(m, -1)
    val y =
      try
        if x.dim() >= 2 then { val mm = w.mm(x.t()); try mm.t() finally mm.close() }
        else w.mv(x.reshape(-1L))
      finally w.close()
    if sharedBudget > 0 && !base.contains(".experts.") && !cachedProj.containsKey(base) then
      val blen = (m.dataLoc.end - m.dataLoc.start) + (if m.hasAffine then (m.scalesLoc.end - m.scalesLoc.start) + (m.biasesLoc.end - m.biasesLoc.start) else 0L)
      if blen > 0 then
        val total = if m.hasAffine then { val so = Checkpoint.alignUp(m.dataLoc.end - m.dataLoc.start, 256); val bo = so + Checkpoint.alignUp(m.scalesLoc.end - m.scalesLoc.start, 256); bo + (m.biasesLoc.end - m.biasesLoc.start) } else blen
        if total <= sharedBudget - sharedUsed0 then cachedProj.put(base, java.lang.Long.valueOf(total))
    Codecs.checkFinite(y); y
  def linear(base: String, x: Tensor): Tensor = { val y = linearOf(base, x); rebuildShared(); y }
  def linearArray(base: String, x: Array[Float]): Array[Float] =
    val t = Tensors.tensorOfFloats(x); try { val y = linear(base, t); try Tensors.toFloatArray(y) finally y.close() } finally t.close()

  // expert SLRU (Payload = data[+scales+biases+nativeScales])
  private var expertBudget = 0L; private var expertReserved = 0L
  private val st = new Array[Long](5)
  private case class EKey(base: String, expert: Int)
  private val expertCache = new HashMap[EKey, Array[Byte]]()
  private val segOf = new HashMap[EKey, Integer](); private val delivered = new HashMap[EKey, java.lang.Boolean]()
  private val q0 = new ArrayDeque[EKey](); private val q1 = new ArrayDeque[EKey]()
  def setExpertCacheBytes(b: Long): Unit =
    expertBudget = math.max(0, b)
    if b == 0 then { expertCache.clear(); expertReserved = 0; q0.clear(); q1.clear(); segOf.clear(); delivered.clear() }
  def expertStatsJson: String =
    s"""{"hits":${st(0)},"misses":${st(1)},"bytes_read":${st(2)},"evictions":${st(3)},"resident_bytes":${st(4)}}"""
  private def slruBytes(q: ArrayDeque[EKey]): Long = { var s = 0L; for k <- q.toArray(new Array[EKey](0)) do { val v = expertCache.get(k); if v != null then s += v.length }; s }
  private def unlink(k: EKey): Unit = if segOf.getOrDefault(k, Integer.valueOf(0)).intValue() == 1 then q1.remove(k) else q0.remove(k)
  private def appendQ(k: EKey): Unit = if segOf.getOrDefault(k, Integer.valueOf(0)).intValue() == 1 then q1.addLast(k) else q0.addLast(k)
  private def touch(k: EKey): Unit =
    val seg = segOf.getOrDefault(k, Integer.valueOf(0)).intValue(); val del = delivered.getOrDefault(k, java.lang.Boolean.FALSE).booleanValue()
    if del && seg == 1 then { st(0) += 1; if !(q1.peekLast() != null && q1.peekLast() == k) then { unlink(k); segOf.put(k, Integer.valueOf(1)); appendQ(k) }; return }
    unlink(k); if del then { st(0) += 1; segOf.put(k, Integer.valueOf(1)) }
    delivered.put(k, java.lang.Boolean.TRUE); appendQ(k)
    val target = expertBudget - expertBudget / 4
    var guard = 0
    while slruBytes(q1) > target && q1.size() > 1 && guard < 1000000 do
      guard += 1; val dem = q1.pollFirst(); if dem != null then { segOf.put(dem, Integer.valueOf(0)); appendQ(dem) }
  private def payload(base: String, expert: Int): Array[Byte] =
    val t = entry(base + ".weight"); val m = matrixEntry(t, base, Integer.valueOf(expert))
    var out = slice(m.dataLoc)
    if m.hasAffine then { out = java.util.Arrays.copyOf(out, out.length + (m.scalesLoc.end - m.scalesLoc.start).toInt); System.arraycopy(slice(m.scalesLoc), 0, out, slice(m.dataLoc).length, slice(m.scalesLoc).length); val d = slice(m.dataLoc); val s = slice(m.scalesLoc); val b = slice(m.biasesLoc); var all = java.util.Arrays.copyOf(d, d.length + s.length + b.length); System.arraycopy(s, 0, all, d.length, s.length); System.arraycopy(b, 0, all, d.length + s.length, b.length); out = all }
    if m.hasNative then { val d = out; val s = slice(m.nativeScales); val all = java.util.Arrays.copyOf(d, d.length + s.length); System.arraycopy(s, 0, all, d.length, s.length); out = all }
    out
  private def expertGet(base: String, expert: Int, scan: Boolean): Int =
    val key = EKey(base, expert)
    if !expertCache.containsKey(key) then
      if expertBudget == 0 then return 0
      val p = payload(base, expert); val nb = p.length.toLong; st(1) += 1
      if nb == 0 || nb > expertBudget then return 0
      while expertReserved + nb > expertBudget do
        val v = if !q0.isEmpty then q0.peekFirst() else q1.peekFirst()
        if v == null then return 0
        unlink(v); val rem = expertCache.remove(v); if rem != null then { st(4) = math.max(0, st(4) - rem.length); expertReserved = math.max(0, expertReserved - rem.length) }; st(3) += 1
      if expertReserved + nb > expertBudget then return 0
      st(2) += nb; st(4) += nb; expertReserved += nb; expertCache.put(key, p); segOf.put(key, Integer.valueOf(0)); delivered.put(key, java.lang.Boolean.FALSE); appendQ(key); 1
    else
      touch(key); 1
  def prefetchExpert(base: String, expert: Int): Int = { expertGet(base, expert, false); 0 }
  def expertLinear(base: String, expert: Int, x: Tensor): Tensor =
    try expertGet(base, expert, false) catch case _: Throwable => ()
    val t = entry(base + ".weight"); val m = matrixEntry(t, base, Integer.valueOf(expert))
    if x == null || (x.dim() < 2 && x.numel() != m.width.toLong) || (x.dim() >= 2 && x.size(1) != m.width.toLong) then throw new IllegalArgumentException(s"$base expert $expert: expected width ${m.width}")
    val w = matrixTensorOf(m, expert)
    try if x.dim() >= 2 then { val mm = w.mm(x.t()); try mm.t() finally mm.close() } else w.mv(x.reshape(-1L))
    finally w.close()

  private var kvFp16Flag = false; private var quantLmHeadFlag = false; private var targetQuantOrd = -1; private var actQuantOrd = 1
  def setKvFp16(e: Boolean): Unit = kvFp16Flag = e
  def kvFp16: Boolean = kvFp16Flag
  def setTargetQuant(ord: Int): Unit = targetQuantOrd = ord
  def targetQuant: Int = targetQuantOrd
  def hasTargetQuant: Boolean = targetQuantOrd >= 0
  def setQuantLmHead(e: Boolean): Unit = quantLmHeadFlag = e
  def quantLmHead: Boolean = quantLmHeadFlag
  def setActQuant(ord: Int): Unit = actQuantOrd = ord
  def actQuant: Int = actQuantOrd
  def memoryStatsJson: String =
    var rss = 0L
    try for line <- Files.readAllLines(Path.of("/proc/self/status")).toArray(new Array[String](0)) do if line.startsWith("VmRSS:") then rss = line.trim.split("\\s+")(1).toLong * 1024 catch case _: Throwable => ()
    val rt = Runtime.getRuntime()
    s"""{"phys_footprint_bytes":${rt.totalMemory() - rt.freeMemory()},"phys_footprint_peak_bytes":0,"rss_peak_bytes":$rss,"metal_allocated_bytes":0}"""
  def hasMistral5Mtp: Boolean = has("model.mtp.weight") || tensorNames.exists(_.contains("mtp"))
  def greedyHead(base: String, vocab: Int, hiddenRows: Tensor): Array[Int] =
    val out = ArrayBuffer.empty[Int]
    if hiddenRows.dim() == 1 then
      val logits = linear(base, hiddenRows)
      try { val n = math.min(vocab.toLong, logits.numel()); val v = logits.narrow(0L, 0L, n); try out += Codecs.greedyToken(v) finally v.close() }
      finally logits.close()
    else
      var r = 0L
      while r < hiddenRows.size(0) do
        val row = hiddenRows.narrow(0L, r, 1L)
        try
          val one = row.reshape(-1L)
          try
            val logits = linear(base, one)
            try { val n = math.min(vocab.toLong, logits.numel()); val v = logits.narrow(0L, 0L, n); try out += Codecs.greedyToken(v) finally v.close() }
            finally logits.close()
          finally one.close()
        finally row.close()
        r += 1
    out.toArray
  def close(): Unit =
    if fastTensors != null then { val it = fastTensors.values().iterator(); while it.hasNext do Tensors.closeQuiet(it.next()); fastTensors.clear() }

object Checkpoint:
  final case class Entry(dtype: String, shape: Array[Long], shard: Int, start: Long, end: Long)
  final case class Loc(shard: Int, start: Long, end: Long)
  def alignUp(n: Long, a: Long): Long = ((n + a - 1) / a) * a
  def le16(b: Array[Byte], off: Int): Int = (b(off) & 255) | ((b(off + 1) & 255) << 8)
  def floatsOf(dtype: String, bytes: Array[Byte]): Array[Float] = dtype match
    case "F32" =>
      val o = new Array[Float](bytes.length / 4); var i = 0
      while i < o.length do { val off = i * 4; o(i) = java.lang.Float.intBitsToFloat((bytes(off) & 255) | ((bytes(off + 1) & 255) << 8) | ((bytes(off + 2) & 255) << 16) | ((bytes(off + 3) & 255) << 24)); i += 1 }
      o
    case "F16" =>
      val o = new Array[Float](bytes.length / 2); var i = 0; while i < o.length do { o(i) = Codecs.f16ToF32(le16(bytes, i * 2)); i += 1 }; o
    case "BF16" =>
      val o = new Array[Float](bytes.length / 2); var i = 0; while i < o.length do { o(i) = Codecs.bf16ToF32(le16(bytes, i * 2)); i += 1 }; o
    case other => throw new IllegalArgumentException(s"unsupported float dtype $other")
  /** Tensor form of a raw safetensors payload slice (checkpoint boundary). */
  def tensorOf(dtype: String, bytes: Array[Byte]): Tensor = dtype match
    case "F32" =>
      val t = Tensors.tensorOfBytes(bytes); try t.view(torch.ScalarType.Float) finally t.close()
    case "BF16" =>
      val t = Tensors.tensorOfBytes(bytes); try { val v = t.view(torch.ScalarType.BFloat16); try v.to(torch.ScalarType.Float) finally v.close() } finally t.close()
    case "F16" =>
      val t = Tensors.tensorOfBytes(bytes); try { val v = t.view(torch.ScalarType.Half); try v.to(torch.ScalarType.Float) finally v.close() } finally t.close()
    case "U8" => Tensors.tensorOfBytes(bytes)
    case "U32" => Tensors.tensorOfBytes(bytes)
    case "I64" => Tensors.tensorOfBytes(bytes)
    case other => throw new IllegalArgumentException(s"unsupported float dtype $other")
  private def readJson(p: Path): JSONObject =
    val b = Files.readAllBytes(p)
    if b.length > (64 << 20) then throw new IllegalArgumentException(s"oversized metadata: $p")
    new JSONObject(new String(b, StandardCharsets.UTF_8))
  def open(dir: Path): Checkpoint =
    val cfg = readJson(dir.resolve("config.json"))
    val mapping = new HashMap[String, String](); val filesSet = new java.util.TreeSet[String]()
    val idx = dir.resolve("model.safetensors.index.json")
    if Files.exists(idx) then
      val o = readJson(idx); val wm = o.getJSONObject("weight_map")
      if wm.length() == 0 then throw new IllegalArgumentException("missing or empty SafeTensors weight_map")
      for t <- JSONObject.getNames(wm) do
        val f = wm.getString(t); val fp = Path.of(f)
        if fp.getNameCount != 1 || !f.endsWith(".safetensors") then throw new IllegalArgumentException(s"invalid shard name: $f")
        mapping.put(t, f); filesSet.add(f)
    else filesSet.add("model.safetensors")
    val shardBytes = ArrayBuffer.empty[Array[Byte]]; val entries = ArrayBuffer.empty[Entry]
    val index = new HashMap[String, Int](); val names = ArrayBuffer.empty[String]
    for f <- filesSet.toArray(new Array[String](0)) do
      val path = dir.resolve(f); val bytes = Files.readAllBytes(path)
      if bytes.length < 8 then throw new IllegalArgumentException(s"not a regular SafeTensors file: $f")
      val shard = shardBytes.size; val before = names.size
      var n = 0L; var i = 0; while i < 8 do { n |= (bytes(i) & 255L) << (8 * i); i += 1 }
      if n == 0 || n > 100000000L then throw new IllegalArgumentException(s"invalid header length $n")
      val hlen = n.toInt
      if 8 + hlen > bytes.length then throw new IllegalArgumentException("truncated safetensors header")
      val hdr = new JSONObject(new String(bytes, 8, hlen, StandardCharsets.UTF_8))
      val keys = ArrayBuffer.empty[String]
      for k <- JSONObject.getNames(hdr) do if k != "__metadata__" then keys += k
      val sorted = keys.sortBy { k => val o = hdr.getJSONObject(k).optJSONArray("data_offsets"); if o != null && o.length() > 0 then o.getLong(0) else 0L }
      for name <- sorted do
        val v = hdr.getJSONObject(name); val dt = v.getString("dtype")
        val sh = v.optJSONArray("shape"); val shape = new Array[Long](if sh == null then 0 else sh.length())
        var j = 0; while j < shape.length do { shape(j) = sh.getLong(j); j += 1 }
        val off = v.getJSONArray("data_offsets"); val s = 8L + hlen + off.getLong(0); val e = 8L + hlen + off.getLong(1)
        if e > bytes.length then throw new IllegalArgumentException(s"tensor $name exceeds shard")
        if index.containsKey(name) then throw new IllegalArgumentException(s"duplicate tensor $name")
        index.put(name, Integer.valueOf(entries.size)); names += name; entries += Entry(dt, shape, shard, s, e)
      if !mapping.isEmpty then
        var k = before; while k < names.size do { if !f.equals(mapping.get(names(k))) then throw new IllegalArgumentException(s"unexpected tensor ${names(k)} in $f"); k += 1 }
      shardBytes += bytes
    if entries.isEmpty || (!mapping.isEmpty && mapping.size() != entries.size) then throw new IllegalArgumentException("missing tensor(s) in SafeTensors checkpoint")
    val gen = if Files.exists(dir.resolve("generation_config.json")) then readJson(dir.resolve("generation_config.json")) else new JSONObject()
    var node: Any = null
    if gen.has("eos_token_id") && !gen.isNull("eos_token_id") then node = gen.get("eos_token_id")
    else if cfg.has("eos_token_id") && !cfg.isNull("eos_token_id") then node = cfg.get("eos_token_id")
    else if cfg.has("text_config") && cfg.getJSONObject("text_config").has("eos_token_id") then node = cfg.getJSONObject("text_config").get("eos_token_id")
    val eos = ArrayBuffer.empty[Int]
    node match
      case a: JSONArray => var i = 0; while i < a.length() do { eos += a.getInt(i); i += 1 }
      case n: Number => eos += n.intValue
      case _ => ()
    val fastMap =
      try Tensors.loadSafetensorsFast(dir, null)
      catch case _: Throwable => new java.util.LinkedHashMap[String, Tensor]()
    println(s"[checkpoint] fast safetensors tensors=${fastMap.size()}")
    new Checkpoint(cfg, shardBytes.toArray, entries, index, names, eos.toList, fastMap)
