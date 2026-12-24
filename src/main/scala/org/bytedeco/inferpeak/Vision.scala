package org.bytedeco.inferpeak

import scala.collection.mutable.ArrayBuffer

/** Replica of vision.rs pure helpers: FNV-1a hash, RFC4648 base64 decode,
  * smart_resize, MRoPE axis bits and PromptMultimodal position build.
  * Image decoding / ViT encode on Metal has no JVM equivalent here; the
  * RGB tensor plumbing mirrors the Rust structs. */
object Vision:
  val maxImageFileBytes: Long = 32L << 20
  val defaultMaxPixelsCap = 4194304

  def fnv1a64(bytes: Array[Byte]): Long =
    var h = 0xcbf29ce484222325L
    for b <- bytes do { h ^= (b & 0xffL); h *= 0x100000001b3L }
    h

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

  def smartResize(height: Int, width: Int, factor: Int, minPx: Int, maxPx: Int): (Int, Int) =
    if height <= 0 || width <= 0 || factor <= 0 then throw new IllegalArgumentException("invalid image or factor dimensions")
    val hi = math.max(height, width).toDouble; val lo = math.min(height, width).toDouble
    if hi / lo > 200.0 then throw new IllegalArgumentException(f"image aspect ratio ${hi / lo}%.1f exceeds 200:1 limit")
    val f = factor.toDouble; val hf = height.toDouble; val wf = width.toDouble
    var hb = math.max(1L, math.round(hf / f)) * factor
    var wb = math.max(1L, math.round(wf / f)) * factor
    if hb * wb > maxPx then
      val beta = math.sqrt((hf * wf) / maxPx)
      hb = math.max(1L, math.floor(hf / beta / f).toLong) * factor
      wb = math.max(1L, math.floor(wf / beta / f).toLong) * factor
    else if hb * wb < minPx then
      val beta = math.sqrt(minPx.toDouble / (hf * wf))
      hb = math.max(1L, math.ceil(hf / f * beta).toLong) * factor
      wb = math.max(1L, math.ceil(wf / f * beta).toLong) * factor
    (hb.toInt, wb.toInt)

  def mropeAxisBits(section: Array[Int], interleaved: Boolean, pairs: Int): Array[Long] =
    if section.length < 3 then throw new IllegalArgumentException("mrope section needs 3")
    val n = math.max(0, math.min(64, pairs))
    val axes = new Array[Byte](64)
    if interleaved then
      for pr <- Array(Array(1, 1), Array(2, 2)) do
        val dim = pr(0); val off = pr(1)
        val end = math.min(math.max(0, section(dim)) * 3, n)
        var idx = off; while idx < end do { axes(idx) = dim.toByte; idx += 3 }
    else
      var off = math.min(math.max(0, section(0)), n)
      for dim <- 1 to 2 do
        val end = math.min(off + math.max(0, section(dim)), n)
        var i = off; while i < end do { axes(i) = dim.toByte; i += 1 }
        off = end
    var lo = 0L; var hi = 0L; var i = 0
    while i < n do
      if i < 32 then lo |= axes(i).toLong << (2 * i) else hi |= axes(i).toLong << (2 * (i - 32))
      i += 1
    Array(lo, hi)

final case class ImageSpan(start: Int, nTokens: Int, gridThw: Array[Int]):
  def end: Int = start + nTokens
  def key: Array[Long] = Array(start.toLong, nTokens.toLong, Vision.fnv1a64(gridThw.map(_.toByte)))

final case class PromptMultimodal(positions: Array[Array[Int]], ropeDelta: Int, axisBits: Array[Long], spans: Array[ImageSpan]):
  def isEmpty: Boolean = spans.length == 0
  def keys: Array[Long] = spans.flatMap(_.key)
  def embedAt(i: Int): Array[Int] = positions(i)
  def mropeAt(i: Int): Array[Int] = positions(i)
  def chunkNeedsMrope(from: Int, to: Int): Boolean = spans.exists(s => s.start < to && s.end > from)
  def chunkMropeFlat(from: Int, to: Int): Array[Int] = positions.slice(from, to).flatten

object PromptMultimodal:
  def build(promptLen: Int, spansIn: Array[ImageSpan], mergeSize: Int, section: Array[Int], interleaved: Boolean, rotaryPairs: Int): PromptMultimodal =
    buildStatic(promptLen, spansIn, mergeSize, Vision.mropeAxisBits(section, interleaved, rotaryPairs))
  def buildStatic(promptLen: Int, spansIn: Array[ImageSpan], mergeSize: Int, axis: Array[Long]): PromptMultimodal =
    if spansIn.length == 0 then PromptMultimodal(Array.empty[Array[Int]], 0, axis, spansIn)
    else
      val spans = spansIn.sortBy(_.start)
      val merge = math.max(1, mergeSize)
      val pos = ArrayBuffer.empty[Array[Int]]
      var st = 0; var cur = 0
      for sp <- spans do
        val textLen = math.max(0, sp.start - st)
        var i = 0; while i < textLen do { pos += Array(cur, cur, cur); cur += 1; i += 1 }
        val lt = math.max(1, sp.gridThw(0)); val lh = math.max(1, sp.gridThw(1) / merge); val lw = math.max(1, sp.gridThw(2) / merge)
        var ti = 0; while ti < lt do
          var hi = 0; while hi < lh do
            var wi = 0; while wi < lw do { pos += Array(cur + ti, cur + hi, cur + wi); wi += 1 }
            hi += 1
          ti += 1
        cur += math.max(lt, math.max(lh, lw)); st = sp.start + sp.nTokens
      if st < promptLen then { var i = st; while i < promptLen do { pos += Array(cur, cur, cur); cur += 1; i += 1 } }
      PromptMultimodal(pos.toArray, cur - promptLen, axis, spans)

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
