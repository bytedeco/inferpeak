package org.bytedeco.inferpeak

import java.nio.file.Path
import org.bytedeco.javacpp.BytePointer
import org.bytedeco.pytorch.{Device, DoubleOptional, LongOptional, Scalar, Tensor, TensorOptions}
import org.bytedeco.pytorch.global.torch
import org.bytedeco.pytorch.global.torch.ScalarType
import ai.huggingface.safetensors.SafeTensors
import ai.huggingface.safetensors.acceleration.FastSafeLoader

/** Tensor-first plumbing: the ONLY boundary between JVM arrays/scalars and
  * `org.bytedeco.pytorch.Tensor`.
  *
  * Convention: the default data type in this engine is `Tensor`. Primitive
  * arrays exist only at file/codec boundaries (packed quant bytes, tokenizer
  * ids, raw safetensors payloads) and inside this conversion layer — never as
  * the compute API of Codecs/Quant/Qwen/Linear/Mistral/Checkpoint/Decoder. */
object Tensors:

  val cpuDevice: Device = new Device(torch.kCPU())

  private def opts(dtype: ScalarType, dev: Device): TensorOptions =
    val o = new TensorOptions(dtype)
    if dev != null then o.device(new org.bytedeco.pytorch.DeviceOptional(dev))
    o
  def f32Options: TensorOptions = opts(ScalarType.Float, null)
  def f32Options(dev: Device): TensorOptions = opts(ScalarType.Float, dev)
  def i64Options: TensorOptions = opts(ScalarType.Long, null)
  def i64Options(dev: Device): TensorOptions = opts(ScalarType.Long, dev)

  def tensorOfFloats(values: Array[Float]): Tensor =
    val o = f32Options; try torch.tensor(values, o) finally o.close()
  def tensorOfFloats(values: Array[Float], dev: Device): Tensor =
    val o = f32Options(dev); try torch.tensor(values, o) finally o.close()
  def tensorOfDoubles(values: Array[Double]): Tensor =
    val o = new TensorOptions(ScalarType.Double); try torch.tensor(values, o) finally o.close()
  def tensorOfLongs(values: Array[Long]): Tensor =
    val o = i64Options; try torch.tensor(values, o) finally o.close()
  def tensorOfLongs(values: Array[Long], dev: Device): Tensor =
    val o = i64Options(dev); try torch.tensor(values, o) finally o.close()
  def tensorOfInts(values: Array[Int]): Tensor =
    val a = new Array[Long](values.length); var i = 0
    while i < values.length do { a(i) = values(i).toLong; i += 1 }
    tensorOfLongs(a)
  def tensorOfBytes(values: Array[Byte]): Tensor =
    val o = new TensorOptions(ScalarType.Byte); try torch.tensor(values, o) finally o.close()

  def empty(shape: Array[Long], dtype: ScalarType, dev: Device): Tensor =
    val o = opts(dtype, dev); try torch.empty(shape, o, new org.bytedeco.pytorch.MemoryFormatOptional()) finally o.close()
  def zeros(shape: Array[Long], dtype: ScalarType, dev: Device): Tensor =
    val o = opts(dtype, dev); try torch.zeros(shape, o) finally o.close()
  def full(shape: Array[Long], value: Double, dtype: ScalarType, dev: Device): Tensor =
    val o = opts(dtype, dev); val s = new Scalar(value)
    try torch.full(shape, s, o) finally { o.close(); s.close() }

  /** Move to device (same tensor returned when already there; caller owns result
    * only when it differs from the input). */
  def toDevice(t: Tensor, dev: Device): Tensor =
    if t == null || dev == null then t else t.to(dev, t.scalar_type())

  /** Borrowed-input cast: returns `t` itself when already F32 (do NOT close it
    * through this alias), otherwise a new owned tensor. */
  def toFloat(t: Tensor): Tensor = if t == null then null else t.to(ScalarType.Float)
  def toLong(t: Tensor): Tensor = if t == null then null else t.to(ScalarType.Long)
  def closeIfConverted(orig: Tensor, converted: Tensor): Unit =
    if orig != null && converted != null && (converted ne orig) then converted.close()

  def toFloatArray(t: Tensor): Array[Float] =
    if t == null then Array.emptyFloatArray
    else
      var cpu: Tensor = null; var c: Tensor = null
      try
        cpu = if t.is_cuda() then t.cpu() else t
        c = cpu.contiguous()
        val out = new Array[Float](c.numel().toInt); c.data_ptr_float().get(out); out
      finally { if c != null then c.close(); if cpu != null && (cpu ne t) then cpu.close() }

  def toLongArray(t: Tensor): Array[Long] =
    if t == null then Array.emptyLongArray
    else
      var cpu: Tensor = null; var c: Tensor = null
      try
        cpu = if t.is_cuda() then t.cpu() else t
        c = cpu.contiguous()
        val out = new Array[Long](c.numel().toInt); c.data_ptr_long().get(out); out
      finally { if c != null then c.close(); if cpu != null && (cpu ne t) then cpu.close() }

  def toIntArray(t: Tensor): Array[Int] = toLongArray(t).map(_.toInt)

  def toByteArray(t: Tensor): Array[Byte] =
    if t == null then Array.emptyByteArray
    else
      var cpu: Tensor = null; var c: Tensor = null
      try
        cpu = if t.is_cuda() then t.cpu() else t
        c = cpu.contiguous()
        val out = new Array[Byte](c.numel().toInt); c.data_ptr_byte().get(out); out
      finally { if c != null then c.close(); if cpu != null && (cpu ne t) then cpu.close() }

  def scalarFloat(t: Tensor): Float =
    var cpu: Tensor = null
    try { cpu = if t.is_cuda() then t.cpu() else t; cpu.item_float() }
    finally if cpu != null && (cpu ne t) then cpu.close()
  def scalarLong(t: Tensor): Long =
    var cpu: Tensor = null
    try { cpu = if t.is_cuda() then t.cpu() else t; cpu.item_long() }
    finally if cpu != null && (cpu ne t) then cpu.close()

  def numel(t: Tensor): Long = if t == null then 0L else t.numel()
  def shapeOf(t: Tensor): Array[Long] =
    val d = t.dim().toInt; val out = new Array[Long](d); var i = 0
    while i < d do { out(i) = t.size(i.toLong); i += 1 }
    out

  def isFiniteAll(t: Tensor): Boolean =
    if t == null then false
    else
      val f = torch.isfinite(t)
      try { val sm = f.sum(); try sm.item_long() == f.numel() finally sm.close() } finally f.close()
  def assertFinite(t: Tensor, what: String): Unit =
    if !isFiniteAll(t) then throw new IllegalArgumentException(s"non-finite value in $what")
  def closeQuiet(t: Tensor): Unit = if t != null then try t.close() catch case _: Throwable => ()

  def cat(parts: Seq[Tensor], dim: Long): Tensor =
    val vec = new org.bytedeco.pytorch.TensorVector()
    try { parts.foreach(p => vec.push_back(p)); torch.cat(vec, dim) } finally vec.close()

  // ---------------- safetensors: FAST loading (default) ----------------

  def shardFiles(dir: Path): Array[Path] =
    val idx = dir.resolve("model.safetensors.index.json")
    if java.nio.file.Files.exists(idx) then
      val obj = new org.json.JSONObject(new String(java.nio.file.Files.readAllBytes(idx), java.nio.charset.StandardCharsets.UTF_8))
      val wm = obj.getJSONObject("weight_map")
      val set = new java.util.TreeSet[String]()
      val keys = org.json.JSONObject.getNames(wm)
      if keys != null then for k <- keys do set.add(wm.getString(k))
      set.toArray(new Array[String](0)).map(f => dir.resolve(f))
    else Array(dir.resolve("model.safetensors"))

  /** Load every shard with FastSafeLoader (multithreaded, copyOut=false) and
    * return live tensors keyed by name. No per-tensor Java byte[] copies. */
  def loadSafetensorsFast(dir: Path, device: Device): java.util.Map[String, Tensor] =
    loadSafetensorsFast(dir, device, _ => true, k => k)

  /** Fast load with key filter + rename. Large shards (>2GB) overflow
    * FastSafeLoader.loadAll's single ByteBuffer limit (int), so fall back to
    * per-tensor loader.load(List(key)) and finally SafeOpen.getTensor --
    * still zero intermediate JVM byte[] copies, one H2D per tensor on CUDA. */
  def loadSafetensorsFast(dir: Path, device: Device, keep: String => Boolean, rename: String => String): java.util.Map[String, Tensor] =
    // FastSafeLoader CUDA from_blob views are unregistered host pointers (ATen
    // getDeviceFromPtr throws); its fast path is the multithreaded pinned-host
    // zero-copy read. Load CPU zero-copy (copyOut=false), then one H2D copy per
    // tensor to the target device. Still zero JVM byte[] copies.
    val opts = new FastSafeLoader.Options()
    opts.threads = math.max(1, Runtime.getRuntime.availableProcessors())
    opts.copyOut = false
    opts.cuda = false
    opts.cudaDevice = 0
    val wantCuda = device != null && device.is_cuda()
    val out = new java.util.LinkedHashMap[String, Tensor]()
    def putOne(key: String, t: Tensor): Unit =
      val nk = rename(key)
      if out.containsKey(nk) then throw new IllegalArgumentException(s"duplicate tensor ${nk}")
      if wantCuda then out.put(nk, t.to(device, t.scalar_type())) else out.put(nk, t)
    for shard <- shardFiles(dir) do
      val loader = new FastSafeLoader(shard, opts)
      try
        val keptKeys = { val ks = new java.util.ArrayList[String](); val it0 = loader.entries().keySet().iterator(); while it0.hasNext do { val k = it0.next(); if keep(k) then ks.add(k) }; ks }
        try
          // <2GB: loadAll bulk path. >=1.9GB: FastSafeLoader bulk views overflow
          // the signed-int ByteBuffer limit and silently corrupt tensors, so go
          // straight to per-tensor SafeOpen (mmap, one H2D copy per tensor).
          if java.nio.file.Files.size(shard) >= 1900000000L then
            val so = SafeTensors.safeOpen(shard)
            try
              var i = 0
              while i < keptKeys.size() do
                putOne(keptKeys.get(i), so.getTensor(keptKeys.get(i)))
                i += 1
            finally so.close()
          else
            val loaded = loader.loadAll()
            val it = loaded.entrySet().iterator()
            while it.hasNext do { val e = it.next(); if keep(e.getKey) then putOne(e.getKey, e.getValue) }
        catch
          case err: Throwable =>
            println(s"[safetensors-fast] bulk load failed (${err.getClass.getSimpleName}: ${err.getMessage}), per-tensor fallback on $shard")
            var i = 0
            while i < keptKeys.size() do
              val k = keptKeys.get(i)
              try
                val one = loader.load(java.util.List.of(k))
                val t = one.get(k)
                if t == null then throw new IllegalStateException("missing " + k)
                putOne(k, t)
              catch
                case _: Throwable =>
                  val so = SafeTensors.safeOpen(shard)
                  try putOne(k, so.getTensor(k)) finally so.close()
              i += 1
      finally loader.close()
    out

  def loadFileFast(path: Path): java.util.Map[String, Tensor] = SafeTensors.loadFileFast(path)

  /** Metadata-only listing via the fast loader (no payload materialization). */
  def fastEntries(dir: Path): Seq[(String, String, Array[Long], Long, Long)] =
    val out = scala.collection.mutable.ArrayBuffer.empty[(String, String, Array[Long], Long, Long)]
    for shard <- shardFiles(dir) do
      val loader = new FastSafeLoader(shard)
      try
        val it = loader.entries().entrySet().iterator()
        while it.hasNext do
          val e = it.next(); val v = e.getValue
          out += ((e.getKey, v.dtype, v.shape.clone(), v.start, v.end))
      finally loader.close()
    out.toSeq
