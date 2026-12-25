package org.bytedeco.inferpeak

import java.awt.image.BufferedImage
import java.io.File
import java.nio.{ByteBuffer, ByteOrder}
import java.nio.file.{Files, Path}
import javax.imageio.ImageIO
import org.bytedeco.javacpp.{BytePointer, Loader}
import org.bytedeco.pytorch.data.gguf.GGUFReader
import org.bytedeco.pytorch.data.safetensors.PlainSafeTensors
import org.bytedeco.pytorch.global.torch
import org.bytedeco.pytorch.global.torch.ScalarType
import org.bytedeco.pytorch.nn.Functional
import org.bytedeco.pytorch.{Device, NoGradGuard, Scalar, ScalarTypeOptional, Tensor}

/** Wan2.2 TI2V-5B single-image pipeline, tensor-first on CPU F32.
  *
  *   prompt -> SentencePiece (UMT5 spiece_model) -> UMT5-XXL encoder
  *          (int8 convrot weights dequantized layer-by-layer with the
  *           Walsh-Hadamard-256 rotation, T5 RMSNorm / gated GELU FFN,
  *           relative-position bias) -> zero-pad to 512 -> DiT text_embedding
  *   DiT: GGUF file decoded by JavaCPP's own GGUFReader/GGMLQuant (Q4_K/Q6_K
  *        dequantized to F32 tensors), patch conv3d, AdaLN modulation,
  *        3D RoPE self-attention, text cross-attention, GELU-tanh FFN;
  *        Euler flow-matching sampler with sigma shift = 3.
  *   VAE: Wan2.2_VAE.safetensors decoder, single-frame (T=1) causal convs
  *        reduced to their last temporal tap, DupUp3D shortcuts,
  *        unpatchify 12 -> 3 channels; latent per-channel de-normalization.
  *
  * CPU-only by design: the dequantized 5B DiT is ~20 GiB of F32 tensors,
  * which leaves the laptop GPU (often busy) untouched.
  */
object WanPipeline:
  final val Dim = 3072
  final val Heads = 24
  final val HeadDim = 128
  final val FfnDim = 14336
  final val Layers = 30
  final val TextDim = 4096
  final val LatentC = 48
  final val Eps = 1e-6

  final val LatMean: Array[Float] = Array(
    -0.2289f, -0.0052f, -0.1323f, -0.2339f, -0.2799f, 0.0174f, 0.1838f, 0.1557f,
    -0.1382f, 0.0542f, 0.2813f, 0.0891f, 0.1570f, -0.0098f, 0.0375f, -0.1825f,
    -0.2246f, -0.1207f, -0.0698f, 0.5109f, 0.2665f, -0.2108f, -0.2158f, 0.2502f,
    -0.2055f, -0.0322f, 0.1109f, 0.1567f, -0.0729f, 0.0899f, -0.2799f, -0.1230f,
    -0.0313f, -0.1649f, 0.0117f, 0.0723f, -0.2839f, -0.2083f, -0.0520f, 0.3748f,
    0.0152f, 0.1957f, 0.1433f, -0.2944f, 0.3573f, -0.0548f, -0.1681f, -0.0667f)
  final val LatStd: Array[Float] = Array(
    0.4765f, 1.0364f, 0.4514f, 1.1677f, 0.5313f, 0.4990f, 0.4818f, 0.5013f,
    0.8158f, 1.0344f, 0.5894f, 1.0901f, 0.6885f, 0.6165f, 0.8454f, 0.4978f,
    0.5759f, 0.3523f, 0.7135f, 0.6804f, 0.5833f, 1.4146f, 0.8986f, 0.5659f,
    0.7069f, 0.5338f, 0.4889f, 0.4917f, 0.4069f, 0.4999f, 0.6866f, 0.4093f,
    0.5709f, 0.6065f, 0.6415f, 0.4944f, 0.5726f, 1.2042f, 0.5458f, 1.6887f,
    0.3971f, 1.0600f, 0.3943f, 0.5537f, 0.5444f, 0.4089f, 0.7468f, 0.7744f)

  def cls(t: Tensor): Unit = if t != null then try t.close() catch case _: Throwable => ()

  def addS(x: Tensor, v: Double): Tensor =
    val s = new Scalar(v); try x.add(s) finally s.close()
  def mulS(x: Tensor, v: Double): Tensor =
    val s = new Scalar(v); try x.mul(s) finally s.close()
  def divS(x: Tensor, v: Double): Tensor =
    val s = new Scalar(v); try x.div(s) finally s.close()

  def f32Of(t: Tensor): Tensor =
    if t == null then null
    else if t.scalar_type().intern() == ScalarType.Float.intern() then t
    else { val c = t.to(ScalarType.Float); t.close(); c }

  def absmax(t: Tensor): Double =
    val m = t.abs().max(); try m.item_double() finally m.close()

  /** Compute device: CUDA when available (weights stay on CPU and are
    * streamed per-op), else CPU. */
  var gpuDev: Device = null
  def dev: Device = if gpuDev != null then gpuDev else Tensors.cpuDevice
  def moveToDev(t: Tensor): Tensor =
    if t == null || t.is_cuda() || gpuDev == null then t else t.to(gpuDev, ScalarType.Float)

  /** JavaCPP torch.tensor(array, options) may ignore the device option, so
    * force-move host-created tensors explicitly. Closes the input when moved. */
  def toDevStrict(t: Tensor, d: Device): Tensor =
    if t == null || d == null || t.is_cuda() then t
    else { val m = t.to(d, t.scalar_type()); t.close(); m }
  def toDevStrict(t: Tensor): Tensor = toDevStrict(t, gpuDev)

  /** y = x @ W^T (+ b). Caller closes x; W/b borrowed. */
  def linear(x: Tensor, w: Tensor, b: Tensor): Tensor =
    val wg = moveToDev(w)
    val bg = if b == null then null else moveToDev(b)
    try
      val origShape = Tensors.shapeOf(x)
      val x2 = if x.dim() == 2 then x else x.reshape(-1L, x.size(x.dim() - 1).toLong)
      val wt = wg.t(); val wc = wt.contiguous(); wt.close()
      var y = x2.mm(wc); wc.close()
      if x2 ne x then x2.close()
      if bg != null then { val r = y.add(bg); y.close(); y = r }
      if x.dim() != 2 then
        val outShape = origShape.clone()
        outShape(outShape.length - 1) = wg.size(0) // out_features, not input dim
        val r = y.reshape(outShape: _*); y.close(); r
      else y
    finally { if wg ne w then wg.close(); if bg != null && (bg ne b) then bg.close() }

  def layerNorm(x: Tensor, w: Tensor, b: Tensor, eps: Double = Eps): Tensor =
    val last = x.dim() - 1
    val opt = new ScalarTypeOptional(ScalarType.Float)
    val mean = try x.mean(Array(last.toLong), true, opt) finally opt.close()
    val xc = x.sub(mean); mean.close()
    val sq = xc.mul(xc)
    val opt2 = new ScalarTypeOptional(ScalarType.Float)
    val va = try sq.mean(Array(last.toLong), true, opt2) finally { opt2.close(); sq.close() }
    val den = addS(va, eps); va.close()
    val rstd = den.rsqrt(); den.close()
    var y = xc.mul(rstd); rstd.close(); xc.close()
    val wm = if w == null then null else moveToDev(w)
    val bm = if b == null then null else moveToDev(b)
    try
      if wm != null then { val pp = y.mul(wm); y.close(); y = pp }
      if bm != null then { val pp = y.add(bm); y.close(); y = pp }
    finally { if wm != null && (wm ne w) then wm.close(); if bm != null && (bm ne b) then bm.close() }
    y

  /** T5 RMSNorm (no mean centering): x * rsqrt(mean(x^2)+eps) * w. */
  def rmsNorm(x: Tensor, w: Tensor, eps: Double = Eps): Tensor =
    val last = x.dim() - 1
    val sq = x.mul(x)
    val opt = new ScalarTypeOptional(ScalarType.Float)
    val ms = try sq.mean(Array(last.toLong), true, opt) finally { opt.close(); sq.close() }
    val den = addS(ms, eps); ms.close()
    val rstd = den.rsqrt(); den.close()
    var y = x.mul(rstd); rstd.close()
    val wm = if w == null then null else moveToDev(w)
    try if wm != null then { val pp = y.mul(wm); y.close(); y = pp }
    finally if wm != null && (wm ne w) then wm.close()
    y

  /** modulate(x, norm, shift, scale) with per-channel [D] shift/scale. */
  def modulate(x: Tensor, w: Tensor, b: Tensor, shift: Tensor, scale: Tensor): Tensor =
    val n = layerNorm(x, w, b)
    val s3 = shift.reshape(1L, 1L, Dim.toLong)
    val c3 = scale.reshape(1L, 1L, Dim.toLong)
    val onePlus = addS(c3, 1.0); c3.close()
    val scaled = n.mul(onePlus); onePlus.close(); n.close()
    val out = scaled.add(s3); scaled.close(); s3.close()
    out

  def mulVec1(x: Tensor, v: Tensor): Tensor =
    val v3 = v.reshape(1L, 1L, Dim.toLong)
    val r = x.mul(v3); v3.close(); r

  // ---------------------------------------------------------------- UMT5 --

  /** Raw access to the int8-convrot UMT5 safetensors file. */
  final class T5File(path: Path):
    val file: PlainSafeTensors = new PlainSafeTensors(path)
    val headerLen: Long =
      val raf = new java.io.RandomAccessFile(path.toFile, "r")
      try
        val b = new Array[Byte](8); raf.readFully(b)
        ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).getLong(0)
      finally raf.close()
    val dataBase: Long = 8L + headerLen

    def info(name: String): PlainSafeTensors.TensorInfo =
      val ti = file.header().get(name)
      if ti == null then throw new IllegalArgumentException(s"missing T5 tensor $name")
      ti

    def raw(name: String): Array[Byte] = file.readRawBytes(name)

    def floats(name: String): Array[Float] =
      val ti = info(name); val bytes = raw(name)
      if ti.dtype == "F32" then
        val out = new Array[Float](ti.numel().toInt)
        ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(out)
        out
      else if ti.dtype == "F16" then
        val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        val out = new Array[Float](ti.numel().toInt)
        var i = 0
        while i < out.length do { out(i) = Codecs.f16ToF32(bb.getShort(i * 2) & 0xffff); i += 1 }
        out
      else throw new IllegalArgumentException(s"$name dtype ${ti.dtype}")

    def smallTensor(name: String, dev: org.bytedeco.pytorch.Device): Tensor =
      val ti = info(name)
      val t = toDevStrict(Tensors.tensorOfFloats(floats(name), dev), dev)
      if ti.shape.length == 0 then t else t.reshape(ti.shape.map(_.toLong): _*)

    /** Walsh-Hadamard-256 convrot dequantization, row-chunked from disk.
      * W = (Q * scale_row / sqrt(256)) passed through the 4-level butterfly. */
    val dequantCache = scala.collection.mutable.HashMap.empty[String, Tensor]
    def clearCache(): Unit =
      dequantCache.values.foreach(cls); dequantCache.clear()

    def dequantWeight(name: String): Tensor =
      dequantCache.get(name) match
        case Some(cached) => cached.clone()
        case None =>
          val r = dequantWeightFresh(name)
          dequantCache(name) = r.clone()
          r

    def dequantWeightFresh(name: String): Tensor =
      val ti = info(name)
      val rows = ti.shape(0).toInt; val cols = ti.shape(1).toInt
      val scale = floats(name.replace(".weight", ".weight_scale"))
      val out = new Array[Float](rows * cols)
      val raf = new java.io.RandomAccessFile(path.toFile, "r")
      try
        raf.seek(dataBase + ti.startOffset)
        var r0 = 0
        while r0 < rows do
          val nr = math.min(256, rows - r0)
          val q = new Array[Byte](nr * cols)
          raf.readFully(q)
          val chunk = dequantConvRot(q, java.util.Arrays.copyOfRange(scale, r0, r0 + nr), nr, cols)
          System.arraycopy(chunk, 0, out, r0 * cols, chunk.length)
          r0 += nr
      finally raf.close()
      Tensors.tensorOfFloats(out).reshape(rows.toLong, cols.toLong)

    def embedRows(ids: Array[Int]): Tensor =
      val ti = info("shared.weight")
      val cols = ti.shape(1).toInt
      val scale = floats("shared.weight_scale")
      val out = new Array[Float](ids.length * cols)
      val raf = new java.io.RandomAccessFile(path.toFile, "r")
      try
        var i = 0
        while i < ids.length do
          val row = new Array[Byte](cols)
          raf.seek(dataBase + ti.startOffset + ids(i).toLong * cols)
          raf.readFully(row)
          val fp = dequantConvRot(row, Array(scale(ids(i))), 1, cols)
          System.arraycopy(fp, 0, out, i * cols, cols)
          i += 1
      finally raf.close()
      Tensors.tensorOfFloats(out).reshape(ids.length.toLong, cols.toLong)

  def dequantConvRot(q: Array[Byte], scale: Array[Float], rows: Int, cols: Int): Array[Float] =
    val group = 256
    val out = new Array[Float](rows * cols)
    val norm = (1.0 / math.sqrt(group)).toFloat
    var r = 0
    while r < rows do
      val base = r * cols
      val sc = scale(r) * norm
      var i = 0
      while i < cols do { out(base + i) = q(base + i) * sc; i += 1 }
      var stride = 1
      while stride < group do
        var b2 = 0
        while b2 + 4 * stride <= cols do
          var j = 0
          while j < stride do
            val i0 = b2 + j; val i1 = i0 + stride; val i2 = i0 + 2 * stride; val i3 = i0 + 3 * stride
            val a = out(base + i0); val bb = out(base + i1); val c = out(base + i2); val d = out(base + i3)
            out(base + i0) = a + bb + c - d
            out(base + i1) = a + bb - c + d  // H4 row2 = [1,1,-1,1]; verified vs comfy_kitchen kron Hadamard
            out(base + i2) = a - bb + c + d
            out(base + i3) = -a + bb + c + d
            j += 1
          b2 += 4 * stride
        stride *= 4
      r += 1
    out

  /** T5 bidirectional relative-position bucket (32 buckets, max distance 128). */
  def relBucket(rel: Int): Int =
    var buckets = if rel > 0 then 16 else 0
    val a = math.abs(rel)
    val maxExact = 8
    buckets += (
      if a < maxExact then a
      else
        val v = maxExact + (math.log(a.toDouble / maxExact) / math.log(128.0 / maxExact) * (16 - maxExact)).toInt
        math.min(v, 15))
    buckets

  /** UMT5-XXL encoder, layer by layer (weights dequantized on demand).
    * Input ids are the real tokens only (no padding). Returns [T,4096] F32. */
  def runUmt5(t5: T5File, ids: Array[Int]): Tensor =
    val T = ids.length
    val embCpu = t5.embedRows(ids)
    var x = moveToDev(embCpu); if x ne embCpu then embCpu.close()
    println(f"[wan][umt5] tokens=$T ids=${ids.take(24).mkString(",")}")
    var layer = 0
    while layer < 24 do
      val p = s"encoder.block.$layer."
      // --- self attention (pre-norm) ---
      val nw0 = t5.smallTensor(p + "layer.0.layer_norm.weight", dev)
      val y = rmsNorm(x, nw0); nw0.close()
      def linW(inp: Tensor, wname: String): Tensor =
        val w = t5.dequantWeight(wname)
        val r = linear(inp, w, null); w.close(); r
      val q0 = linW(y, p + "layer.0.SelfAttention.q.weight")
      val k0 = linW(y, p + "layer.0.SelfAttention.k.weight")
      val v0 = linW(y, p + "layer.0.SelfAttention.v.weight")
      y.close()
      val kS = mulS(k0, 8.0); k0.close() // keys scaled by sqrt(d_head); SDPA applies 1/sqrt(d)
      def heads(t: Tensor): Tensor =
        val r4 = t.reshape(1L, T.toLong, 64L, 64L)
        val hp = r4.permute(0L, 2L, 1L, 3L)
        val c = hp.contiguous(); cls(r4); cls(hp); cls(t); c
      val qh = heads(q0); val kh = heads(kS); val vh = heads(v0)
      // relative position bias [32,64] embedding -> [1,64,T,T]
      val emb = t5.smallTensor(p + "layer.0.SelfAttention.relative_attention_bias.weight", dev)
      val bucketArr = new Array[Long](T * T)
      var qi = 0
      while qi < T do
        var ki = 0
        while ki < T do { bucketArr(qi * T + ki) = relBucket(ki - qi).toLong; ki += 1 }
        qi += 1
      val idxT = toDevStrict(Tensors.tensorOfLongs(bucketArr, dev))
      val biasFlat = emb.index_select(0L, idxT); idxT.close(); emb.close()
      val bias3 = biasFlat.reshape(T.toLong, T.toLong, 64L); biasFlat.close()
      val biasP = bias3.permute(2L, 0L, 1L); bias3.close()
      val bias = biasP.unsqueeze(0L); biasP.close()
      val biasG = toDevStrict(bias)
      val biasOpt = new org.bytedeco.pytorch.TensorOptional(biasG)
      val scaleOpt = new org.bytedeco.pytorch.DoubleOptional()
      val att = try torch.scaled_dot_product_attention(qh, kh, vh, biasOpt, 0.0, false, scaleOpt, false)
        finally { biasOpt.close(); scaleOpt.close() }
      biasG.close(); qh.close(); kh.close(); vh.close()
      // att is [1,64,T,64]: transpose to [1,T,64,64] before flattening, else heads interleave wrongly
      val attP = att.permute(0L, 2L, 1L, 3L); att.close()
      val attC = attP.contiguous(); attP.close()
      val att2 = attC.reshape(T.toLong, TextDim.toLong); attC.close()
      val ao = linW(att2, p + "layer.0.SelfAttention.o.weight"); att2.close()
      val x1 = x.add(ao); x.close(); ao.close(); x = x1
      // --- gated FFN (pre-norm, GELU-tanh) ---
      val nw1 = t5.smallTensor(p + "layer.1.layer_norm.weight", dev)
      val y2 = rmsNorm(x, nw1); nw1.close()
      val g0 = linW(y2, p + "layer.1.DenseReluDense.wi_0.weight")
      val g1 = linW(y2, p + "layer.1.DenseReluDense.wi_1.weight")
      y2.close()
      val act = torch.gelu(g0, "tanh")
      g0.close()
      val prod = act.mul(g1); act.close(); g1.close()
      val fo = linW(prod, p + "layer.1.DenseReluDense.wo.weight"); prod.close()
      val x2 = x.add(fo); x.close(); fo.close(); x = x2
      if layer == 0 || layer == 23 then
        println(f"[wan][umt5] layer $layer done absmax=${absmax(x)}%.4f")
      layer += 1
    val fw = t5.smallTensor("encoder.final_layer_norm.weight", dev)
    val out = rmsNorm(x, fw); fw.close(); x.close()
    out

  /** SentencePiece encoding via the embedded spiece_model proto. */
  def encodePrompt(t5: T5File, prompt: String): Array[Int] =
    Loader.load(classOf[org.bytedeco.sentencepiece.presets.sentencepiece])
    val proto = t5.raw("spiece_model")
    val sp = new org.bytedeco.sentencepiece.SentencePieceProcessor()
    val bp = new BytePointer(proto: _*)
    try
      val st = sp.LoadFromSerializedProto(bp)
      println(s"[wan][sp] load status ok=${st.ok()}")
      val vec = sp.EncodeAsIds(prompt)
      try
        val arr = vec.get()
        val seq: Seq[Int] = Option(arr).map(_.toSeq.map(_.toInt)).getOrElse(Seq.empty).dropWhile(_ == 2)
        val withEos: Seq[Int] = if seq.nonEmpty && seq.last == 1 then seq else seq :+ 1
        withEos.take(512).toArray
      finally vec.close()
    finally { bp.close(); sp.close() }

  // ----------------------------------------------------------------- DiT --

  /** Correct GGML Q6_K dequantization (gguf/ggml layout). The JavaCPP
    * GGMLQuant.dequantQ6_K is wrong: it treats the int8 scales as unsigned
    * and omits the -32 code offset (and interleaves nibbles), which corrupts
    * every Q6_K tensor (ffn.2, attn v in all 30 blocks). Verified against
    * Python gguf dequantize. Block = 210 bytes: ql[128] qh[64] scales[16] d(f16). */
  def dequantQ6K(bytes: Array[Byte]): Array[Float] =
    val nBlocks = bytes.length / 210
    val out = new Array[Float](nBlocks * 256)
    var blk = 0
    while blk < nBlocks do
      val base = blk * 210
      val dAll = Codecs.f16ToF32(
        (bytes(base + 208).toInt & 0xff) | ((bytes(base + 209).toInt & 0xff) << 8))
      var g = 0
      while g < 8 do
        var m = 0
        while m < 32 do
          val qlByte = bytes(base + (g / 4) * 64 + (g % 2) * 32 + m).toInt & 0xff
          val nib = if (g % 4) / 2 == 0 then qlByte & 0x0f else qlByte >> 4
          val qhByte = bytes(base + 128 + (g / 4) * 32 + m).toInt & 0xff
          val code = (((qhByte >> ((g % 4) * 2)) & 0x03) << 4) | nib
          val lin = g * 32 + m
          val scale = bytes(base + 192 + lin / 16).toFloat // signed int8
          out(blk * 256 + lin) = dAll * scale * (code - 32)
          m += 1
        g += 1
      blk += 1
    out

  def ggufTensor(reader: GGUFReader, file: Path, name: String): Tensor =
    val info = reader.tensorInfos().get(name)
    if info != null && info.ggmlType == 14 then // GGML_TYPE_Q6_K
      val bytes = new Array[Byte](info.nBytes().toInt)
      val raf = new java.io.RandomAccessFile(file.toFile, "r")
      try
        raf.seek(reader.tensorDataOffset() + info.offset)
        raf.readFully(bytes)
      finally raf.close()
      val flat = dequantQ6K(bytes)
      Tensors.tensorOfFloats(flat).reshape(info.shape.map(_.toLong): _*)
    else f32Of(reader.loadTensor(name))

  def loadDiT(path: Path): Map[String, Tensor] =
    val reader = new GGUFReader(path.toFile)
    try
      val m = scala.collection.mutable.HashMap.empty[String, Tensor]
      val it = reader.tensorInfos().entrySet().iterator()
      var bytes = 0L
      while it.hasNext do
        val e = it.next()
        m(e.getKey) = ggufTensor(reader, path, e.getKey)
        bytes += e.getValue.nBytes()
      println(f"[wan][dit] GGUF tensors=${m.size} raw=${bytes / 1073741824.0}%.2f GiB")
      m.toMap
    finally reader.close()

  def sinusoidal(t: Double): Tensor =
    val half = 128
    val arr = new Array[Float](256)
    var i = 0
    while i < half do
      val ang = t * math.pow(10000.0, -i.toDouble / half).toFloat
      arr(i) = math.cos(ang).toFloat
      arr(half + i) = math.sin(ang).toFloat
      i += 1
    toDevStrict(Tensors.tensorOfFloats(arr, dev)).reshape(1L, 256L)

  /** 3D RoPE cos/sin [L,64] for a single latent frame on an hLen x wLen grid.
    * Angle sign convention matches ComfyUI apply_rope1 (out0 = x0*cos + x1*sin). */
  def ropeCosSin(hLen: Int, wLen: Int): (Tensor, Tensor) =
    val axes = Array(44, 42, 42)
    val L = hLen * wLen
    val cos = new Array[Float](L * 64)
    val sin = new Array[Float](L * 64)
    var off = 0
    var p = 0
    while p < L do
      val hh = p / wLen; val ww = p % wLen
      val pos = Array(0, hh, ww)
      off = 0
      var ax = 0
      while ax < 3 do
        val d = axes(ax); val half = d / 2
        var i = 0
        while i < half do
          val frac = if half == 1 then 0.0 else (d - 2).toDouble / d * i.toDouble / (half - 1)
          val omega = math.pow(10000.0, -frac)
          val ang = pos(ax) * omega
          cos(p * 64 + off + i) = math.cos(ang).toFloat
          sin(p * 64 + off + i) = math.sin(ang).toFloat
          i += 1
        off += half
        ax += 1
      p += 1
    (toDevStrict(Tensors.tensorOfFloats(cos, dev)).reshape(L.toLong, 64L),
     toDevStrict(Tensors.tensorOfFloats(sin, dev)).reshape(L.toLong, 64L))

  def ropeApply2(x: Tensor, cos: Tensor, sin: Tensor): Tensor =
    val L = x.size(1)
    val xr = x.reshape(1L, L, Heads.toLong, 64L, 2L); x.close()
    val x0 = xr.select(4L, 0L); val x1 = xr.select(4L, 1L); xr.close()
    val cv = cos.reshape(1L, L, 1L, 64L)
    val sv = sin.reshape(1L, L, 1L, 64L)
    // Comfy _apply_rope1: freqs[...,0]=[cos,sin]^T, freqs[...,1]=[-sin,cos]^T
    // out[0]=x0*cos - x1*sin ; out[1]=x0*sin + x1*cos
    val t0 = x0.mul(cv); val t1 = x1.mul(sv)
    val out0 = t0.sub(t1); t0.close(); t1.close()
    val t2 = x1.mul(cv); val t3 = x0.mul(sv)
    val out1 = t2.add(t3); t2.close(); t3.close()
    x0.close(); x1.close()
    val stacked = Tensors.stack(Seq(out0, out1), 4L)
    out0.close(); out1.close()
    val r = stacked.reshape(1L, L, Heads.toLong, HeadDim.toLong)
    stacked.close()
    r

  def qkvHeads(x: Tensor, w: Map[String, Tensor], p: String, rope: Option[(Tensor, Tensor)]): Tensor =
    val q = linear(x, w(p + "q.weight"), w(p + "q.bias"))
    val qn = rmsNorm(q, w(p + "norm_q.weight")); q.close()
    val q4 = rope match
      case Some((cos, sin)) => ropeApply2(qn.reshape(1L, qn.size(1), Heads.toLong, HeadDim.toLong), cos, sin)
      case None => val r4 = qn.reshape(1L, qn.size(1), Heads.toLong, HeadDim.toLong); qn.close(); r4
    q4

  def attnHeads4(x: Tensor, w: Map[String, Tensor], p: String): Tensor =
    val v = linear(x, w(p + "v.weight"), w(p + "v.bias"))
    val r4 = v.reshape(1L, v.size(1), Heads.toLong, HeadDim.toLong); v.close(); r4

  def kHeads(x: Tensor, w: Map[String, Tensor], p: String, rope: Option[(Tensor, Tensor)]): Tensor =
    val k = linear(x, w(p + "k.weight"), w(p + "k.bias"))
    val kn = rmsNorm(k, w(p + "norm_k.weight")); k.close()
    rope match
      case Some((cos, sin)) => ropeApply2(kn.reshape(1L, kn.size(1), Heads.toLong, HeadDim.toLong), cos, sin)
      case None => val r4 = kn.reshape(1L, kn.size(1), Heads.toLong, HeadDim.toLong); kn.close(); r4

  def sdpa(q4: Tensor, k4: Tensor, v4: Tensor): Tensor =
    def toH(t: Tensor): Tensor =
      val hp = t.permute(0L, 2L, 1L, 3L)
      val c = hp.contiguous(); hp.close(); t.close(); c
    val qh = toH(q4); val kh = toH(k4)
    val vh = v4.permute(0L, 2L, 1L, 3L)
    val vhc = vh.contiguous(); vh.close(); v4.close()
    val o = torch.scaled_dot_product_attention(qh, kh, vhc)
    qh.close(); kh.close(); vhc.close()
    val op = o.permute(0L, 2L, 1L, 3L)
    val oc = op.contiguous(); op.close(); o.close()
    val L = oc.size(1)
    val r = oc.reshape(1L, L, Dim.toLong); oc.close()
    r

  /** One DiT forward. latent [1,48,1,H,W] -> velocity [1,48,1,H,W]. Caller closes latent. */
  def ditForward(w: Map[String, Tensor], latent: Tensor, tModel: Double,
                 ctx3072: Tensor, cos: Tensor, sin: Tensor): Tensor =
    val H = latent.size(3); val Wd = latent.size(4)
    val hLen = H / 2; val wLen = Wd / 2
    val pw = moveToDev(w("patch_embedding.weight")); val pb = moveToDev(w("patch_embedding.bias"))
    val conv = try Functional.conv3d(latent, pw, pb,
      Array(1L, 2L, 2L), Array(0L, 0L, 0L), Array(1L, 1L, 1L), 1L)
      finally { if pw ne w("patch_embedding.weight") then pw.close(); if pb ne w("patch_embedding.bias") then pb.close() }
    latent.close()
    val flat = conv.flatten(2L, 4L); conv.close()  // 5D [1,C,1,hL,wL] -> [1,C,L]
    val tr = flat.transpose(1L, 2L)
    var x = tr.contiguous(); tr.close(); flat.close()
    // time embedding
    val se = sinusoidal(tModel)
    val te0 = linear(se, w("time_embedding.0.weight"), w("time_embedding.0.bias")); se.close()
    val te0s = torch.silu(te0); te0.close()
    val e = linear(te0s, w("time_embedding.2.weight"), w("time_embedding.2.bias")); te0s.close()
    val es = torch.silu(e)
    val proj = linear(es, w("time_projection.1.weight"), w("time_projection.1.bias")); es.close()
    val proj6 = proj.reshape(1L, 6L, Dim.toLong); proj.close()
    def modVec(blockPrefix: String, i: Int): Tensor =
      val mp = moveToDev(w(blockPrefix + "modulation"))
      val mpv = mp.reshape(1L, 6L, Dim.toLong)
      val pair = mpv.add(proj6); mpv.close(); if mp ne w(blockPrefix + "modulation") then mp.close()
      val sel = pair.select(1L, i.toLong)
      val r = sel.reshape(Dim.toLong)
      pair.close(); sel.close()
      r
    var blk = 0
    while blk < Layers do
      val p = s"blocks.$blk."
      val m0 = modVec(p, 0); val m1 = modVec(p, 1); val m2 = modVec(p, 2)
      val m3 = modVec(p, 3); val m4 = modVec(p, 4); val m5 = modVec(p, 5)
      // self-attention (norm1 = plain LayerNorm, no affine)
      val y0 = modulate(x, null, null, m0, m1); m0.close(); m1.close()
      val q4 = qkvHeads(y0, w, p + "self_attn.", Some((cos, sin)))
      val k4 = kHeads(y0, w, p + "self_attn.", Some((cos, sin)))
      val v4 = attnHeads4(y0, w, p + "self_attn."); y0.close()
      val sa = sdpa(q4, k4, v4)
      val so = linear(sa, w(p + "self_attn.o.weight"), w(p + "self_attn.o.bias")); sa.close()
      val gated = mulVec1(so, m2); so.close(); m2.close()
      val x1 = x.add(gated); x.close(); gated.close(); x = x1
      // cross-attention (norm3 affine LayerNorm)
      val xn = layerNorm(x, w(p + "norm3.weight"), w(p + "norm3.bias"))
      val cq = qkvHeads(xn, w, p + "cross_attn.", None); xn.close()
      val ck = kHeads(ctx3072, w, p + "cross_attn.", None)
      val cv = attnHeads4(ctx3072, w, p + "cross_attn.")
      val ca = sdpa(cq, ck, cv)
      val co = linear(ca, w(p + "cross_attn.o.weight"), w(p + "cross_attn.o.bias")); ca.close()
      val x2 = x.add(co); x.close(); co.close(); x = x2
      // FFN (norm2 plain LayerNorm)
      val y1 = modulate(x, null, null, m3, m4); m3.close(); m4.close()
      val f0 = linear(y1, w(p + "ffn.0.weight"), w(p + "ffn.0.bias")); y1.close()
      val fa = torch.gelu(f0, "tanh"); f0.close()
      val f1 = linear(fa, w(p + "ffn.2.weight"), w(p + "ffn.2.bias")); fa.close()
      val fg = mulVec1(f1, m5); f1.close(); m5.close()
      val x3 = x.add(fg); x.close(); fg.close(); x = x3
      blk += 1
    proj6.close()
    // head
    val hmSrc = moveToDev(w("head.modulation"))
    val hm = hmSrc.reshape(1L, 2L, Dim.toLong).add(e.reshape(1L, 1L, Dim.toLong))
    if hmSrc ne w("head.modulation") then hmSrc.close()
    val hShift = hm.select(1L, 0L).reshape(Dim.toLong)
    val hScale = hm.select(1L, 1L).reshape(Dim.toLong)
    hm.close()
    val hy = modulate(x, null, null, hShift, hScale); hShift.close(); hScale.close(); x.close(); e.close()
    val tok = linear(hy, w("head.head.weight"), w("head.head.bias")); hy.close()
    // unpatchify: [1,L,192] -> [1,48,1,H,W]
    val L = hLen * wLen
    val g = tok.reshape(1L, hLen, wLen, 2L, 2L, LatentC.toLong); tok.close()
    val gp = g.permute(0L, 5L, 1L, 3L, 2L, 4L)
    val gc = gp.contiguous(); g.close(); gp.close()
    val out = gc.reshape(1L, LatentC.toLong, 1L, H, Wd)
    gc.close()
    out

  def textEmbed(w: Map[String, Tensor], ctx512: Tensor): Tensor =
    val h = linear(ctx512, w("text_embedding.0.weight"), w("text_embedding.0.bias"))
    val a = torch.gelu(h, "tanh"); h.close()
    val o = linear(a, w("text_embedding.2.weight"), w("text_embedding.2.bias")); a.close()
    val u = o.unsqueeze(0L); o.close()
    u

  def sigmaOf(tIdx: Int): Double =
    // Comfy WAN2.x ModelSamplingDiscreteFlow: shift=8.0, sigma = shift*x/(1+(shift-1)*x)
    val x = (tIdx + 1) / 1000.0
    8.0 * x / (1.0 + 7.0 * x)

  // ----------------------------------------------------------------- VAE --

  final class Vae(path: Path):
    private val all: java.util.Map[String, Tensor] = Tensors.loadFileFast(path)
    val w: Map[String, Tensor] =
      val m = scala.collection.mutable.HashMap.empty[String, Tensor]
      val it = all.entrySet().iterator()
      while it.hasNext do
        val e = it.next()
        if e.getKey.startsWith("decoder.") || e.getKey.startsWith("conv2.") then
          m(e.getKey) = f32Of(e.getValue)
      m.toMap

    def convSqueezed(x5: Tensor, prefix: String, pad: Long): Tensor =
      val wt = moveToDev(w(prefix + "weight"))
      val bs = moveToDev(w(prefix + "bias"))
      val xs = x5.squeeze(2L)
      val y = try Functional.conv2d(xs, wt, bs, 1L, pad, 1L, 1L)
        finally { if wt ne w(prefix + "weight") then wt.close(); if bs ne w(prefix + "bias") then bs.close() }
      xs.close()
      val u = y.unsqueeze(2L); y.close()
      u

    /** CausalConv3d on a single frame: kernel_t=3 uses only the last tap. */
    def causal3(x5: Tensor, prefix: String): Tensor =
      val wt = w(prefix + "weight")
      val bs = w(prefix + "bias")
      if wt.dim() == 5 then
        val kt = wt.size(2)
        val tap = wt.narrow(2L, Long.box(kt - 1), 1L)
        val tap4 = tap.reshape(wt.size(0), wt.size(1), wt.size(3), wt.size(4))
        tap.close()
        val xs = x5.squeeze(2L)
        val pad = if kt == 3 then 1L else 0L
        val tapG = moveToDev(tap4); val bsG = moveToDev(bs)
        val y = try Functional.conv2d(xs, tapG, bsG, 1L, pad, 1L, 1L)
          finally { if tapG ne tap4 then tapG.close(); if bsG ne bs then bsG.close() }
        xs.close(); tap4.close()
        val u = y.unsqueeze(2L); y.close()
        u
      else convSqueezed(x5, prefix, 1L)

    def rmsChannel(x5: Tensor, gammaName: String): Tensor =
      val C = x5.size(1)
      val gammaCpu = w(gammaName)
      val gammaG = moveToDev(gammaCpu)
      val gamma = gammaG.reshape(1L, C, 1L, 1L, 1L)
      val sq = x5.mul(x5)
      val opt = new ScalarTypeOptional(ScalarType.Float)
      val ms = try sq.mean(Array(1L), true, opt) finally { opt.close(); sq.close() }
      val rms = ms.sqrt(); ms.close()
      val normed = x5.div(rms); rms.close()
      // Comfy RMS_norm: F.normalize(x,dim=1)*sqrt(C)*gamma == x/sqrt(mean(x^2))*gamma (sqrt(C) cancels). Extra sqrt(C) here saturated VAE activations.
      val out = normed.mul(gamma); normed.close(); gamma.close()
      if gammaG ne gammaCpu then gammaG.close()
      out

    def residual(x5: Tensor, p: String): Tensor =
      val sc: Tensor =
        if w.contains(p + "shortcut.weight") then causal3(x5, p + "shortcut.") else x5.clone()
      val h1 = rmsChannel(x5, p + "residual.0.gamma")
      val s1 = torch.silu(h1); h1.close()
      val c1 = causal3(s1, p + "residual.2."); s1.close()
      val h2 = rmsChannel(c1, p + "residual.3.gamma")
      val s2 = torch.silu(h2); h2.close()
      val c2 = causal3(s2, p + "residual.6."); s2.close()
      val out = c2.add(sc); c2.close(); sc.close()
      out

    def attnBlock(x5: Tensor, p: String): Tensor =
      val C = x5.size(1); val H = x5.size(3); val Wd = x5.size(4)
      val h = rmsChannel(x5, p + "norm.gamma")
      val qkv = convSqueezed(h, p + "to_qkv.", 0L); h.close()
      val q = qkv.narrow(1L, 0L, C); val k = qkv.narrow(1L, C, C); val v = qkv.narrow(1L, 2 * C, C)
      qkv.close()
      def tokens(t: Tensor): Tensor =
        val sq = t.squeeze(2L); t.close()
        val pm = sq.permute(0L, 2L, 3L, 1L); sq.close()
        val c = pm.contiguous(); pm.close()
        val r = c.reshape(H * Wd, C); c.close()
        r
      val qt = tokens(q); val kt = tokens(k); val vt = tokens(v)
      val ktT = kt.t(); val kfc = ktT.contiguous(); ktT.close(); kt.close()
      val scores0 = qt.mm(kfc); kfc.close()
      val scores = divS(scores0, math.sqrt(C.toDouble)); scores0.close()
      val probs = torch.softmax(scores, 1L); scores.close()
      val att = probs.mm(vt); probs.close(); qt.close(); vt.close()
      val a4 = att.reshape(1L, H, Wd, C); att.close()
      val pm = a4.permute(0L, 3L, 1L, 2L)
      val ac = pm.contiguous(); pm.close(); a4.close()
      val a5 = ac.unsqueeze(2L); ac.close()
      val proj = convSqueezed(a5, p + "proj.", 0L); a5.close()
      val out = proj.add(x5); proj.close()
      out

    def dupUp(x5: Tensor, inC: Long, outC: Long, factorT: Long = 1L): Tensor =
      // Comfy DupUp3D exact (single frame, first_chunk): repeat_interleave repeats,
      // view (outC, factorT, 2, 2, T, H, W), permute, then keep last temporal copy.
      val factor = factorT * 4
      val repeats = (outC * factor / inC).toInt
      val idx = new Array[Long](inC.toInt * repeats)
      var c = 0
      while c < inC do
        var r = 0
        while r < repeats do { idx(c * repeats + r) = c.toLong; r += 1 }
        c += 1
      val idxT = toDevStrict(Tensors.tensorOfLongs(idx, dev))
      val xr = x5.index_select(1L, idxT); idxT.close()
      val H = x5.size(3); val Wd = x5.size(4)
      val v = xr.reshape(1L, outC, factorT, 2L, 2L, 1L, H, Wd); xr.close()
      val pm = v.permute(0L, 1L, 5L, 2L, 6L, 3L, 7L, 4L); v.close()
      val cc = pm.contiguous(); pm.close()
      val r5 = cc.reshape(1L, outC, factorT, H * 2, Wd * 2); cc.close()
      if factorT > 1 then
        val sliced = r5.narrow(2L, factorT - 1, 1L); r5.close(); sliced
      else r5

    def upNearest2(x5: Tensor): Tensor =
      val H = x5.size(3).toInt; val Wd = x5.size(4).toInt
      def dupIdx(n: Int): Tensor =
        val a = new Array[Long](n * 2)
        var i = 0
        while i < n do { a(2 * i) = i.toLong; a(2 * i + 1) = i.toLong; i += 1 }
        toDevStrict(Tensors.tensorOfLongs(a, dev))
      val ih = dupIdx(H); val iw = dupIdx(Wd)
      val a = x5.index_select(3L, ih); ih.close()
      val b = a.index_select(4L, iw); iw.close(); a.close()
      b

    def resampleUp(x5: Tensor, prefix: String): Tensor =
      val up = upNearest2(x5)
      val y = convSqueezed(up, prefix + "1.", 1L); up.close()
      y

    def decode(z5: Tensor): Tensor =
      var x = causal3(z5, "conv2."); z5.close()
      val c1 = causal3(x, "decoder.conv1."); x.close(); x = c1
      val m0 = residual(x, "decoder.middle.0."); x.close(); x = m0
      val m1 = attnBlock(x, "decoder.middle.1."); x.close(); x = m1
      val m2 = residual(x, "decoder.middle.2."); x.close(); x = m2
      val stages = Array((1024L, 1024L), (1024L, 1024L), (1024L, 512L), (512L, 256L))
      var st = 0
      while st < 4 do
        val base = s"decoder.upsamples.$st."
        val xcopy = x.clone()
        var j = 0
        while j < 3 do
          val r = residual(x, base + s"upsamples.$j."); x.close(); x = r
          j += 1
        if st < 3 then
          val main = resampleUp(x, base + "upsamples.3.resample."); x.close()
          val sc = dupUp(xcopy, stages(st)._1, stages(st)._2, if st < 2 then 2L else 1L); xcopy.close() // WanVAE temperal_upsample=[True,True,False]
          val sum = main.add(sc); main.close(); sc.close(); x = sum
        else xcopy.close()
        st += 1
      val h = rmsChannel(x, "decoder.head.0.gamma"); x.close()
      val s = torch.silu(h); h.close()
      val y = causal3(s, "decoder.head.2."); s.close()
      // unpatchify 12 -> 3
      val ys = y.squeeze(2L); y.close()
      val H2 = ys.size(2); val W2 = ys.size(3)
      val g = ys.reshape(1L, 3L, 2L, 2L, H2, W2); ys.close()
      val pm = g.permute(0L, 1L, 4L, 3L, 5L, 2L); g.close()
      val cc = pm.contiguous(); pm.close()
      val out = cc.reshape(1L, 3L, H2 * 2, W2 * 2); cc.close()
      out

  def savePng(rgb: Tensor, out: Path): Unit =
    val H = rgb.size(2).toInt; val Wd = rgb.size(3).toInt
    val px = Tensors.toFloatArray(rgb)
    val img = new BufferedImage(Wd, H, BufferedImage.TYPE_INT_RGB)
    var yy = 0
    while yy < H do
      var xx = 0
      while xx < Wd do
        def ch(c: Int): Int =
          val v = px((c * H + yy) * Wd + xx) * 0.5f + 0.5f
          math.max(0, math.min(255, math.round(v * 255f)))
        img.setRGB(xx, yy, (ch(0) << 16) | (ch(1) << 8) | ch(2))
        xx += 1
      yy += 1
    if out.getParent != null then Files.createDirectories(out.getParent)
    ImageIO.write(img, "png", out.toFile)
    println(s"[wan] wrote $out ${Wd}x$H")

  def denorm(x: Tensor): Tensor =
    val mean = toDevStrict(Tensors.tensorOfFloats(LatMean, dev)).reshape(1L, 48L, 1L, 1L, 1L)
    val std = toDevStrict(Tensors.tensorOfFloats(LatStd, dev)).reshape(1L, 48L, 1L, 1L, 1L)
    val s = x.mul(std); std.close()
    val o = s.add(mean); mean.close(); s.close()
    o

object wanMain:
  def main(args: Array[String]): Unit =
    if args.length > 0 && args(0) == "__vae__" then
      val ng0 = new NoGradGuard()
      try
        val bytes = java.nio.file.Files.readAllBytes(Path.of("/tmp/vae_z.bin"))
        val n = bytes.length / 4
        val arr = new Array[Float](n)
        java.nio.ByteBuffer.wrap(bytes).order(java.nio.ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(arr)
        WanPipeline.gpuDev = null
        val z = Tensors.tensorOfFloats(arr).reshape(1L, 48L, 1L, 24L, 24L)
        val vae = new WanPipeline.Vae(Path.of("/home/muller/models/Wan2.2-TI2V-5B-GGUF/VAE/Wan2.2_VAE.safetensors"))
        val out = vae.decode(z)
        val shp = s"${out.size(0)}x${out.size(1)}x${out.size(2)}x${out.size(3)}"
        val vals = Tensors.toFloatArray(out); out.close()
        var mx = 0.0f; var i = 0
        while i < vals.length do { if math.abs(vals(i)) > mx then mx = math.abs(vals(i)); i += 1 }
        println(f"[vaedbg] shape=$shp absmax=$mx%.6f first8=${vals.take(8).mkString(",")}")
        val bb = java.nio.ByteBuffer.allocate(vals.length * 4).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        bb.asFloatBuffer().put(vals); java.nio.file.Files.write(Path.of("/tmp/vae_scala.bin"), bb.array())
        println("[vaedbg] wrote /tmp/vae_scala.bin")
      finally ng0.close()
      return
    if args.length > 0 && args(0) == "__dit__" then
      val ng0 = new NoGradGuard()
      try
        if sys.env.get("WAN_FORCE_GPU").exists(_.contains("1")) then
          WanPipeline.gpuDev = new Device(torch.kCUDA(), 0.toByte)
        else WanPipeline.gpuDev = null
        def loadBin(path: String): Array[Float] =
          val bytes = java.nio.file.Files.readAllBytes(Path.of(path))
          val arr = new Array[Float](bytes.length / 4)
          java.nio.ByteBuffer.wrap(bytes).order(java.nio.ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(arr)
          arr
        val w = WanPipeline.loadDiT(Path.of("/home/muller/models/Wan2.2-TI2V-5B-GGUF/Wan2.2-TI2V-5B-Q4_K_M.gguf"))
        val ctxArr = loadBin("/tmp/dit_ctx.bin")
        val latArr = loadBin("/tmp/dit_lat.bin")
        val ctx512 = Tensors.tensorOfFloats(ctxArr).reshape(512L, 4096L)
        val ctx3072 = WanPipeline.textEmbed(w, ctx512); ctx512.close()
        val lat = Tensors.tensorOfFloats(latArr).reshape(1L, 48L, 1L, 24L, 24L)
        val (cos, sin) = WanPipeline.ropeCosSin(12, 12)
        val out = WanPipeline.ditForward(w, lat, 500.0, ctx3072, cos, sin)
        val shp = s"${out.size(0)}x${out.size(1)}x${out.size(2)}x${out.size(3)}x${out.size(4)}"
        val vals = Tensors.toFloatArray(out); out.close(); ctx3072.close(); cos.close(); sin.close()
        var mx = 0.0f; var n2 = 0.0; var i = 0
        while i < vals.length do { val a = math.abs(vals(i)); if a > mx then mx = a; n2 += vals(i).toDouble * vals(i); i += 1 }
        println(f"[ditdbg] shape=$shp absmax=$mx%.6f norm=${math.sqrt(n2)}%.6f first8=${vals.take(8).mkString(",")}")
        val bb = java.nio.ByteBuffer.allocate(vals.length * 4).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        bb.asFloatBuffer().put(vals); java.nio.file.Files.write(Path.of("/tmp/dit_scala.bin"), bb.array())
        println("[ditdbg] wrote /tmp/dit_scala.bin")
      finally ng0.close()
      return
    if args.length > 0 && args(0) == "__ctx__" then
      val ng0 = new NoGradGuard()
      try
        if sys.env.get("WAN_FORCE_GPU").exists(_.contains("1")) then
          WanPipeline.gpuDev = new Device(torch.kCUDA(), 0.toByte)
        else WanPipeline.gpuDev = null
        val prompt = if args.length > 1 then args(1) else "A majestic tiger with orange and black stripes roaring in a lush green jungle, wildlife photography, highly detailed, natural light"
        val t5 = new WanPipeline.T5File(Path.of("/home/muller/models/Wan2.2-ComfyUI/split_files/text_encoders/umt5_xxl_int8_convrot.safetensors"))
        val ids = WanPipeline.encodePrompt(t5, prompt)
        println(s"[ctxdbg] ids(${ids.length})=${ids.mkString(",")}")
        val out = WanPipeline.runUmt5(t5, ids)
        val arr = Tensors.toFloatArray(out); out.close()
        var n2 = 0.0; var fmx = 0.0f; var i = 0
        while i < arr.length do { n2 += arr(i).toDouble * arr(i); if math.abs(arr(i)) > fmx then fmx = math.abs(arr(i)); i += 1 }
        println(f"[ctxdbg] umt5 norm=${math.sqrt(n2)}%.6f absmax=$fmx%.6f first8=${arr.take(8).mkString(",")}")
        val padded = new Array[Float](512 * 4096)
        System.arraycopy(arr, 0, padded, 0, math.min(arr.length, padded.length))
        val bb = java.nio.ByteBuffer.allocate(padded.length * 4).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        bb.asFloatBuffer().put(padded); java.nio.file.Files.write(Path.of("/tmp/ctx512.bin"), bb.array())
        println("[ctxdbg] wrote /tmp/ctx512.bin")
      finally ng0.close()
      return
    if args.length > 0 && args(0) == "__debug__" then
      val ng0 = new NoGradGuard()
      try
        val t5 = new WanPipeline.T5File(Path.of("/home/muller/models/Wan2.2-ComfyUI/split_files/text_encoders/umt5_xxl_int8_convrot.safetensors"))
        val ids = Array(320, 113102, 1931, 1)
        val emb = t5.embedRows(ids)
        println(s"[dbg] emb shape=${emb.size(0)}x${emb.size(1)}")
        for r <- ids.indices do
          val row = emb.select(0L, r.toLong)
          val vals = Tensors.toFloatArray(row); row.close()
          var n2 = 0.0; var i = 0
          while i < vals.length do { n2 += vals(i).toDouble * vals(i); i += 1 }
          println(f"[dbg] emb row id=${ids(r)} norm=${math.sqrt(n2)}%.6f first8=${vals.take(8).mkString(",")}")
        emb.close()
        val fin = WanPipeline.runUmt5(t5, ids)
        val fv = Tensors.toFloatArray(fin); fin.close()
        var fn2 = 0.0; var fmx = 0.0f; var fi = 0
        while fi < fv.length do { fn2 += fv(fi).toDouble * fv(fi); if math.abs(fv(fi)) > fmx then fmx = math.abs(fv(fi)); fi += 1 }
        println(f"[dbg] umt5final shape=4x4096 norm=${math.sqrt(fn2)}%.6f absmax=$fmx%.6f first8=${fv.take(8).mkString(",")}")
        val qw = t5.dequantWeight("encoder.block.0.layer.0.SelfAttention.q.weight")
        val qv = Tensors.toFloatArray(qw)
        println(f"[dbg] t5 q.weight shape=${qw.size(0)}x${qw.size(1)} first8row0=${qv.take(8).mkString(",")}")
        qw.close()
        t5.clearCache()
        val reader = new GGUFReader(Path.of("/home/muller/models/Wan2.2-TI2V-5B-GGUF/Wan2.2-TI2V-5B-Q4_K_M.gguf").toFile)
        try
          for name <- Array("blocks.0.self_attn.norm_q.weight", "blocks.0.self_attn.norm_k.weight", "blocks.0.cross_attn.norm_q.weight", "blocks.0.cross_attn.norm_k.weight", "blocks.0.modulation", "blocks.0.norm3.weight", "blocks.0.norm3.bias", "head.modulation", "blocks.0.ffn.2.weight", "blocks.0.self_attn.v.weight", "blocks.0.cross_attn.v.weight", "text_embedding.0.weight", "blocks.0.self_attn.q.weight", "blocks.0.ffn.0.weight", "patch_embedding.weight", "time_embedding.0.weight") do
            val ten = WanPipeline.ggufTensor(reader, Path.of("/home/muller/models/Wan2.2-TI2V-5B-GGUF/Wan2.2-TI2V-5B-Q4_K_M.gguf"), name)
            val arr = Tensors.toFloatArray(ten)
            val shp = (0 until ten.dim().toInt).map(i => ten.size(i.toLong)).mkString("x")
            println(f"[dbg] gguf $name shape=$shp first8=${arr.take(8).mkString(",")}")
            var n2 = 0.0; var mx = 0.0f; var i = 0
            while i < arr.length do { n2 += arr(i).toDouble * arr(i); if math.abs(arr(i)) > mx then mx = math.abs(arr(i)); i += 1 }
            println(f"[dbg] gguf $name norm=${math.sqrt(n2)}%.6f absmax=$mx%.6f")
            ten.close()
        finally reader.close()
      finally ng0.close()
      return
    val ditPath = Path.of(sys.env.getOrElse("WAN_DIT",
      "/home/muller/models/Wan2.2-TI2V-5B-GGUF/Wan2.2-TI2V-5B-Q4_K_M.gguf"))
    val vaePath = Path.of(sys.env.getOrElse("WAN_VAE",
      "/home/muller/models/Wan2.2-TI2V-5B-GGUF/VAE/Wan2.2_VAE.safetensors"))
    val t5Path = Path.of(sys.env.getOrElse("WAN_T5",
      "/home/muller/models/Wan2.2-ComfyUI/split_files/text_encoders/umt5_xxl_int8_convrot.safetensors"))
    val latent = if args.length > 2 then args(2).toInt else 24
    val steps = if args.length > 3 then args(3).toInt else 12
    val seed = if args.length > 4 then args(4).toLong else 42L
    // Wan TI2V is conditioned with classifier-free guidance in normal use.
    // WAN_CFG=1 disables it for controlled comparisons.
    val cfgScale = sys.env.get("WAN_CFG").flatMap(s => scala.util.Try(s.toDouble).toOption).getOrElse(5.0)
    val negPrompt = sys.env.getOrElse("WAN_NEG", "Bright tones, overexposed, static, blurred image, subtitles, style, works, paintings, images, static, overall gray, worst quality, low quality, JPEG compression artifacts, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many legs, forward direction")
    val jobs: Array[(String, String)] =
      if args.length >= 2 then Array((args(0), args(1)))
      else Array(
        ("A majestic tiger with orange and black stripes roaring in a lush green jungle, wildlife photography, highly detailed, natural light",
          "results/wan-tiger.png"),
        ("A majestic male lion with a full golden mane standing on the savanna at sunset, wildlife photography, highly detailed, natural light",
          "results/wan-lion.png"))
    val cudaOk = try torch.cuda_is_available() catch case _: Throwable => false
    if cudaOk then WanPipeline.gpuDev = new Device(torch.kCUDA(), 0.toByte)
    println(s"[wan] device=${WanPipeline.dev} cuda=$cudaOk")
    val ng = new NoGradGuard()
    try
      val t0 = System.nanoTime()
      // ---- text encoding (layer-by-layer, before the big DiT load) ----
      val t5 = new WanPipeline.T5File(t5Path)
      def encodeCtx(prompt: String): Tensor =
        val ids = WanPipeline.encodePrompt(t5, prompt)
        val out = WanPipeline.runUmt5(t5, ids)
        val arr = Tensors.toFloatArray(out); out.close()
        val padded = new Array[Float](512 * 4096)
        System.arraycopy(arr, 0, padded, 0, math.min(arr.length, padded.length))
        val m = WanPipeline.toDevStrict(Tensors.tensorOfFloats(padded, WanPipeline.dev)).reshape(512L, 4096L)
        println(f"[wan][umt5] encoded '${prompt.take(40)}...' absmax=${WanPipeline.absmax(m)}%.4f")
        m
      val ctxs = jobs.map { case (prompt, _) => encodeCtx(prompt) }
      val negCtx = if cfgScale == 1.0 then null else encodeCtx(negPrompt)
      t5.clearCache()
      // ---- DiT weights via JavaCPP GGUFReader ----
      val w = WanPipeline.loadDiT(ditPath)
      val vae = new WanPipeline.Vae(vaePath)
      println(f"[wan] setup ${(System.nanoTime() - t0) / 1e9}%.1fs")
      val (cos, sin) = WanPipeline.ropeCosSin(latent / 2, latent / 2)
      jobs.zipWithIndex.foreach { case ((prompt, outPath), ji) =>
        val ctx3072 = WanPipeline.textEmbed(w, ctxs(ji)); ctxs(ji).close()
        val neg3072 = if negCtx == null then null else WanPipeline.textEmbed(w, negCtx)
        torch.manual_seed(seed + ji)
        val opts = Tensors.f32Options(WanPipeline.dev)
        var x =
          try torch.randn(Array(1L, 48L, 1L, latent.toLong, latent.toLong), opts)
          finally opts.close()
        x = WanPipeline.toDevStrict(x);
        var step = 0
        while step < steps do
          val tIdx = math.max(0, 999 - math.round(step.toDouble * 1000.0 / steps).toInt)
          val sigma = WanPipeline.sigmaOf(tIdx)
          val sigmaNext =
            if step + 1 < steps then
              WanPipeline.sigmaOf(math.max(0, 999 - math.round((step + 1).toDouble * 1000.0 / steps).toInt))
            else 0.0
          val xs = System.nanoTime()
          val velPos = WanPipeline.ditForward(w, x.clone(), sigma * 1000.0, ctx3072, cos, sin)
          val vel =
            if neg3072 == null then velPos
            else
              val velNeg = WanPipeline.ditForward(w, x.clone(), sigma * 1000.0, neg3072, cos, sin)
              val diff = velPos.sub(velNeg)
              val scaled = WanPipeline.mulS(diff, cfgScale); diff.close()
              val guided = velNeg.add(scaled)
              velNeg.close(); scaled.close(); velPos.close()
              guided
          val ds = sigmaNext - sigma
          val upd = WanPipeline.mulS(vel, ds); vel.close()
          val xn = x.add(upd); x.close(); upd.close(); x = xn
          println(f"[wan] img$ji step ${step + 1}/$steps t=$tIdx sigma=$sigma%.4f->$sigmaNext%.4f absmax=${WanPipeline.absmax(x)}%.4f ${(System.nanoTime() - xs) / 1e9}%.1fs")
          System.gc()
          try { torch.emptyCache() } catch { case _: Throwable => () }
          step += 1
        ctx3072.close()
        if neg3072 != null then neg3072.close()
        val zGpu = WanPipeline.denorm(x); x.close()
        // Run VAE decode on CPU: DiT streaming leaves the CUDA caching allocator
        // nearly full on this 8 GiB card and GPU decode OOMs in the up blocks.
        val savedDev = WanPipeline.gpuDev
        WanPipeline.gpuDev = null
        try { torch.emptyCache() } catch { case _: Throwable => () }
        System.gc()
        val z = zGpu.to(Tensors.cpuDevice, ScalarType.Float); zGpu.close()
        val rgb = vae.decode(z); z.close()
        WanPipeline.gpuDev = savedDev
        try { torch.emptyCache() } catch { case _: Throwable => () }
        WanPipeline.savePng(rgb, Path.of(outPath)); rgb.close()
        System.gc()
      }
      if negCtx != null then negCtx.close()
      cos.close(); sin.close()
      println(f"[wan] ALL DONE ${(System.nanoTime() - t0) / 1e9}%.1fs")
    finally ng.close()
