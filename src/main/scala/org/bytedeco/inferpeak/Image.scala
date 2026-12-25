package org.bytedeco.inferpeak

import org.bytedeco.pytorch.{Device, Scalar, Tensor}
import org.bytedeco.pytorch.global.torch
import org.bytedeco.pytorch.global.torch.ScalarType
import org.bytedeco.pytorch.nn.Functional

/** Image tensor plumbing (Tensor-first).
  *
  * Pipeline: encoded bytes (PNG/JPEG via ImageIO, or raw RGB) -> Float
  * tensor [1,3,H,W] in [0,1] -> Vision.smartResizeTensor -> bilinear
  * resize -> patchify (unfold) -> [N, 3*ph*pw] patch rows ->
  * optional 2D conv patch embedding -> spatial merge (2x2) ->
  * [merged, hidden] visual tokens ready for Multimodal.scatter.
  *
  * All compute is torch ops; host code only does container decode
  * (ImageIO) and shape bookkeeping.
  */
object Images:
  val defaultPatch = 14
  val defaultMerge = 2

  /** Raw RGB bytes (row-major HWC, 3 bytes/px) -> Float [1,3,H,W] /255. Caller closes. */
  def fromRgbBytes(rgb: Array[Byte], height: Int, width: Int): Tensor =
    if height <= 0 || width <= 0 || rgb.length < height * width * 3 then
      throw new IllegalArgumentException(s"rgb buffer too small for ${height}x${width}")
    val hwc = Tensors.tensorOfBytes(java.util.Arrays.copyOf(rgb, height * width * 3))
    try
      val f = hwc.to(ScalarType.Float).reshape(height.toLong, width.toLong, 3L)
      try
        val chw = f.permute(2L, 0L, 1L)
        try
          val out = chw.unsqueeze(0L).div(new Scalar(255.0)); chw.close(); out
        finally {}
      finally f.close()
    finally hwc.close()

  /** Float tensor [1,3,H,W] or [3,H,W] from a host HWC float array. Caller closes result. */
  def fromHwcFloats(px: Array[Float], height: Int, width: Int): Tensor =
    val t = Tensors.tensorOfFloats(px).reshape(height.toLong, width.toLong, 3L)
    try
      val chw = t.permute(2L, 0L, 1L)
      try chw.unsqueeze(0L) finally chw.close()
    finally t.close()

  /** Decode PNG/JPEG/GIF/BMP bytes with ImageIO -> Float [1,3,H,W] /255. Caller closes. */
  def decodeBytes(bytes: Array[Byte]): Tensor =
    val img = javax.imageio.ImageIO.read(java.io.ByteArrayInputStream(bytes))
    if img == null then throw new IllegalArgumentException("unsupported or corrupt image bytes")
    val h = img.getHeight(); val w = img.getWidth()
    val px = new Array[Float](h * w * 3)
    var y = 0
    while y < h do
      var x = 0
      while x < w do
        val rgb = img.getRGB(x, y)
        val o = (y * w + x) * 3
        px(o) = ((rgb >> 16) & 0xff).toFloat / 255.0f
        px(o + 1) = ((rgb >> 8) & 0xff).toFloat / 255.0f
        px(o + 2) = (rgb & 0xff).toFloat / 255.0f
        x += 1
      y += 1
    fromHwcFloats(px, h, w)

  def decodeInput(input: ImageInput): Tensor = decodeBytes(input.loadBytes)

  /** [1,3,H,W] -> smart-resized [1,3,H',W'] tensor (bilinear). Caller closes both in/out as usual. */
  def smartResizeImage(x: Tensor, factor: Int, minPx: Int, maxPx: Int): Tensor =
    val h = x.size(2); val w = x.size(3)
    val hw = Tensors.tensorOfLongs(Array(h, w))
    try
      val target = Vision.smartResizeTensor(hw, factor, minPx, maxPx)
      try resizeBilinear(x, Tensors.scalarLong(target.select(0L, 0L)).toInt, Tensors.scalarLong(target.select(0L, 1L)).toInt)
      finally target.close()
    finally hw.close()

  def resizeBilinear(x: Tensor, newH: Int, newW: Int): Tensor =
    if newH <= 0 || newW <= 0 then throw new IllegalArgumentException("resize target must be positive")
    Functional.interpolate(x, Array(newH.toLong, newW.toLong), "bilinear", false)

  /** Patchify [1,3,H,W] (H,W divisible by patch) -> [gh*gw, 3*patch*patch] rows in raster order. Caller closes. */
  def patchify(x: Tensor, patch: Int): Tensor =
    if patch <= 0 then throw new IllegalArgumentException("patch size must be positive")
    val h = x.size(2); val w = x.size(3)
    if h % patch != 0 || w % patch != 0 then throw new IllegalArgumentException(s"image ${h}x${w} not divisible by patch $patch")
    val u1 = x.unfold(2L, patch.toLong, patch.toLong)          // [1,3,gh,pw?,W] -> [1,3,gh,patch,W]
    try
      val u2 = u1.unfold(4L, patch.toLong, patch.toLong)      // [1,3,gh,patch,gw,patch]
      try
        val p = u2.permute(0L, 2L, 4L, 1L, 3L, 5L)            // [1,gh,gw,3,patch,patch]
        try
          val c = p.contiguous()
          try c.reshape((h / patch) * (w / patch), 3L * patch * patch) finally c.close()
        finally p.close()
      finally u2.close()
    finally u1.close()

  /** Conv patch embedding: [1,3,H,W] --conv2d(kernel=patch,stride=patch)--> [gh*gw, outCh]. Caller closes result. */
  def patchEmbedConv(x: Tensor, weight: Tensor, bias: Tensor, patch: Int): Tensor =
    val y = Functional.conv2d(x, weight, bias, patch.toLong, 0L, 1L, 1L)
    try
      val c = y.flatten(2L, 3L).contiguous()
      try c.t().clone() finally c.close()
    finally y.close()

  /** Spatial merge 2x2 (Qwen-VL pixel shuffle merge): [gh*gw, C] -> [gh/2*gw/2, C*4],
    * order preserved (a b / c d) to match HF `view(gh/2,2,gw/2,2,C).permute(...).flatten`. Caller closes. */
  def spatialMerge(rows: Tensor, gh: Int, gw: Int, merge: Int = 2): Tensor =
    if merge <= 1 then rows.clone()
    if gh % merge != 0 || gw % merge != 0 then throw new IllegalArgumentException(s"grid ${gh}x${gw} not divisible by merge $merge")
    val c = rows.size(1)
    val rc = rows.contiguous()
    val g = rc.reshape(gh.toLong / merge, merge.toLong, gw.toLong / merge, merge.toLong, c)
    try
      val p = g.permute(0L, 2L, 1L, 3L, 4L)
      try
        val cc = p.contiguous(); p.close()
        try cc.reshape((gh / merge) * (gw / merge), c * merge * merge) finally cc.close()
      finally {}
    finally { g.close(); rc.close() }

  /** grid_thw [t, h/patch, w/patch] for an image tensor [1,3,H,W]. */
  def gridThw(x: Tensor, patch: Int, merge: Int = 2): Array[Int] =
    val h = math.max(1, x.size(2).toInt / patch); val w = math.max(1, x.size(3).toInt / patch)
    Array(1, h, w)

  /** Merged visual token count for grid (requires patch & merge divisibility upstream). */
  def mergedTokenCount(gridThw: Array[Int], merge: Int): Int =
    val lh = math.max(1, gridThw(1) / math.max(1, merge)); val lw = math.max(1, gridThw(2) / math.max(1, merge))
    math.max(1, gridThw(0)) * lh * lw
