package org.bytedeco.inferpeak

import org.bytedeco.pytorch.{Device, Scalar, ScalarTypeOptional, Tensor, TensorOptional}
import org.bytedeco.pytorch.global.torch
import org.bytedeco.pytorch.global.torch.ScalarType

/** Self-developed Qwen3-VL vision tower (Tensor-first), faithful to HF
  * `Qwen3VLVisionModel` (transformers 4.57):
  *
  *   patch_embed (Conv3d as matmul, WITH bias)
  *   + fast_pos_embed_interpolate (bilinear over the 48x48 pos table,
  *     then permuted to merge-block-major to match the processor order)
  *   -> 24 blocks: LayerNorm(eps=1e-6) -> fused qkv -> axial 2-D RoPE
  *      (rotate-half, fp32) -> SDPA -> proj -> GELU-tanh MLP (fc1/fc2)
  *   -> main merger: pre-shuffle LayerNorm(1024) -> view(-1,4096)
  *      -> fc1 -> GELU -> fc2  => [merged, 2048]
  *   -> deepstack mergers (after blocks 5/11/17): shuffle FIRST to
  *      [merged,4096] -> LayerNorm(4096) -> fc1 -> GELU -> fc2
  *
  * This replaces JavaCPP `QwenVisionTower.forward`, whose output exploded
  * to ~2.1e30 on this build (RMSNorm-based blocks + dropped pos_embed).
  * All weights are read directly from cloned checkpoint tensors.
  * Caller owns returned tensors and must close them.
  */
object QwenVisionInfer:
  private def cls(t: Tensor): Unit = if t != null then try t.close() catch case _: Throwable => ()
  private def absmax(t: Tensor): Double =
    val m = t.abs().max(); try m.item_double() finally m.close()
  private def shapeStr(t: Tensor): String = t.shape().mkString("[", ",", "]")

  private def toDtypeDev(t: Tensor, dt: ScalarType, dev: Device): Tensor =
    var r = t
    if r.scalar_type().intern() != dt.intern() then r = r.to(dt)
    if dev != null && !r.is_cuda() then { val m = r.to(dev, dt); if r != t then r.close(); r = m }
    r

  private var lnCalls = 0
  private def layerNorm(x: Tensor, w: Tensor, b: Tensor, eps: Double = 1e-6): Tensor =
    lnCalls += 1
    val dbg = lnCalls <= 2
    // Manual LayerNorm: JavaCPP torch.layer_norm binding returns garbage
    // (~4e33) on this build for [3700,1024] FP32; mean/var path is exact and
    // matches nn.LayerNorm(eps=1e-6) with weight+bias. biased var (divide by N).
    val dt = x.scalar_type()
    val last = x.dim() - 1
    val xf = if dt.intern() != ScalarType.Float.intern() then x.to(ScalarType.Float) else x
    val meanOpt = new ScalarTypeOptional(ScalarType.Float)
    val mean = try xf.mean(Array(last.toLong), true, meanOpt) finally meanOpt.close()
    val xc0 = xf.sub(mean); mean.close()
    val varOpt = new ScalarTypeOptional(ScalarType.Float)
    val sq = xc0.mul(xc0)
    val varT = try sq.mean(Array(last.toLong), true, varOpt) finally { varOpt.close(); sq.close() }
    val epsS = new Scalar(eps); val denom0 = varT.add(epsS); epsS.close(); varT.close()
    val rstd = denom0.rsqrt(); denom0.close()
    val normed = xc0.mul(rstd); rstd.close(); xc0.close()
    if dbg then println(f"[vit][LN#$lnCalls] xAbsmax=${absmax(x)}%.4f meanAbsmax=${{ val mm=xf; 0.0 }} normedAbsmax=${absmax(normed)}%.4f wAbsmax=${if w==null then -1.0 else absmax(w)}%.4f bAbsmax=${if b==null then -1.0 else absmax(b)}%.4f wDtype=${if w==null then "null" else w.scalar_type()} wCuda=${if w==null then false else w.is_cuda()}")
    var y: Tensor = normed
    if w != null then
      val wc = if w.scalar_type().intern() != ScalarType.Float.intern() then w.to(ScalarType.Float) else w
      val prod = normed.mul(wc); normed.close(); if wc != w then wc.close()
      y = prod
    if b != null then
      val bc = if b.scalar_type().intern() != ScalarType.Float.intern() then b.to(ScalarType.Float) else b
      val summed = y.add(bc); y.close(); if bc != b then bc.close()
      y = summed
    if xf != x then xf.close()
    if dt.intern() != ScalarType.Float.intern() then { val m = y.to(dt); y.close(); m } else y

  private def linear(x: Tensor, w: Tensor, b: Tensor): Tensor =
    val dt = w.scalar_type()
    val xc = toDtypeDev(x, dt, if w.is_cuda() then w.device() else null)
    val wt0 = w.t()
    val wt = wt0.contiguous(); wt0.close()
    val y = xc.mm(wt); wt.close()
    if xc != x then xc.close()
    if b == null then y
    else
      val bc = toDtypeDev(b, dt, if w.is_cuda() then w.device() else null)
      val r = y.add(bc); y.close()
      if bc != b then bc.close()
      r

  private def rotateHalf(x: Tensor): Tensor =
    val hd = x.size(3) / 2
    val x1 = x.narrow(3L, 0L, hd)
    val x2 = x.narrow(3L, hd, hd)
    val neg = x2.neg(); x2.close()
    val r = Tensors.cat(Seq(neg, x1), 3L); neg.close(); x1.close(); r

  /** Bilinear-interpolated pos_embed in merge-block-major order. Caller closes. */
  private def posEmbedInterp(posW: Tensor, grid: Array[Int], merge: Int, dev: Device): Tensor =
    val side = math.sqrt(posW.size(0).toDouble).toInt
    val h = grid(1) / 1; val wdt = grid(2)
    def axis(n: Int): Array[(Int, Int, Double)] =
      Array.tabulate(n) { i =>
        val v = if n <= 1 then 0.0 else i.toDouble * (side - 1) / (n - 1)
        val fl = math.floor(v).toInt
        (fl, math.min(side - 1, fl + 1), v - fl)
      }
    val ha = axis(h); val wa = axis(wdt)
    val n = h * wdt
    val idxArr = new Array[Long](4 * n)
    val wArr = new Array[Float](4 * n)
    var p = 0
    var yi = 0
    while yi < h do
      var xi = 0
      while xi < wdt do
        val (hf, hc, dh) = ha(yi); val (wf, wc, dw) = wa(xi)
        val corners = Array(hf * side + wf, hf * side + wc, hc * side + wf, hc * side + wc)
        val ws = Array((1 - dh) * (1 - dw), (1 - dh) * dw, dh * (1 - dw), dh * dw)
        var c = 0
        while c < 4 do { idxArr(c * n + p) = corners(c).toLong; wArr(c * n + p) = ws(c).toFloat; c += 1 }
        xi += 1; p += 1
      yi += 1
    val idxCpu = Tensors.tensorOfLongs(idxArr, dev)
    val idxT = if posW.is_cuda() && !idxCpu.is_cuda() then { val m = idxCpu.to(posW.device(), idxCpu.scalar_type()); idxCpu.close(); m } else idxCpu
    println(s"[vit] posW cuda=${posW.is_cuda()} idx cuda=${idxT.is_cuda()} side=$side grid=${grid.mkString(",")}")
    val emb = posW.index_select(0L, idxT); idxT.close()
    val wCpu = Tensors.tensorOfFloats(wArr, dev)
    val wFull = if posW.is_cuda() && !wCpu.is_cuda() then { val m = wCpu.to(posW.device(), wCpu.scalar_type()); wCpu.close(); m } else wCpu
    var acc: Tensor = null
    var c = 0
    while c < 4 do
      val e = emb.narrow(0L, c.toLong * n, n.toLong)
      val ws2 = wFull.narrow(0L, c.toLong * n, n.toLong).reshape(n.toLong, 1L)
      val wsd = ws2.to(posW.scalar_type()); ws2.close()
      val prod = e.mul(wsd); e.close(); wsd.close()
      if acc == null then acc = prod else { val s = acc.add(prod); acc.close(); prod.close(); acc = s }
      c += 1
    emb.close(); wFull.close()
    // raster [h,w,D] -> merge-block-major [lh,m,lw,m,D] permuted (0,2,1,3,4)
    val d = acc.size(1)
    val lh = h / merge; val lw = wdt / merge
    val g = acc.reshape(lh.toLong, merge.toLong, lw.toLong, merge.toLong, d)
    val perm = g.permute(0L, 2L, 1L, 3L, 4L); g.close()
    val out = perm.contiguous().reshape(n.toLong, d); perm.close(); acc.close()
    out

  /** Axial 2-D RoPE cos/sin [1,1,N,headDim] (fp32). Caller closes both. */
  private def axialCosSin(grid: Array[Int], merge: Int, headDim: Int, dev: Device): (Tensor, Tensor) =
    val h = grid(1); val wdt = grid(2)
    val lh = h / merge; val lw = wdt / merge
    val dim = headDim / 2                       // 32
    val perAxis = dim / 2                       // 16
    val invFreq = Array.tabulate(perAxis)(i => 1.0 / math.pow(10000.0, (2.0 * i) / dim))
    val n = h * wdt
    val table = new Array[Float](n * dim)
    var idx = 0
    var bh = 0
    while bh < lh do
      var bw = 0
      while bw < lw do
        var ih = 0
        while ih < merge do
          var iw = 0
          while iw < merge do
            val hh = bh * merge + ih; val ww = bw * merge + iw
            var j = 0
            while j < perAxis do
              table(idx * dim + j) = (hh * invFreq(j)).toFloat
              table(idx * dim + perAxis + j) = (ww * invFreq(j)).toFloat
              j += 1
            idx += 1; iw += 1
          ih += 1
        bw += 1
      bh += 1
    val tabCpu = Tensors.tensorOfFloats(table, dev).reshape(n.toLong, dim.toLong)
    val tab = if dev != null && dev.`type`().intern() == org.bytedeco.pytorch.global.torch.kCUDA().intern() && !tabCpu.is_cuda() then { val m = tabCpu.to(dev, ScalarType.Float); tabCpu.close(); m } else tabCpu
    val emb1 = tab.reshape(n.toLong, dim.toLong)
    val emb = Tensors.cat(Seq(emb1, emb1.clone()), 1L); emb1.close(); tab.close()
    val cos = emb.cos().reshape(1L, 1L, n.toLong, headDim.toLong)
    val sin = emb.sin().reshape(1L, 1L, n.toLong, headDim.toLong)
    emb.close()
    (cos, sin)

  /** Group 2x2 merge blocks: input rows are ALREADY merge-block-major
    * (processor order: (bh,bw) block, then (ih,iw) inside), so grouping is
    * a plain reshape [N,1024] -> [N/4,4096] with NO permutation. (The old
    * reshape+permute treated the input as raster order and scrambled
    * neighbouring blocks - the DeepStack features were garbage.)
    * Caller closes. */
  private def shuffleMerge(x: Tensor, grid: Array[Int], merge: Int): Tensor =
    val d = x.size(1)
    val xc = x.contiguous()
    val out = xc.reshape(-1L, d * merge * merge)
    if xc != x then xc.close()
    out

  private def merger(preNorm4096: Boolean, x: Tensor, prefix: String, w: Map[String, Tensor],
                     grid: Array[Int], merge: Int): Tensor =
    // preNorm4096=false: LN(1024) then view(-1,4096) (main merger, pre-shuffle norm)
    // preNorm4096=true : shuffle to 4096 then LN(4096) (deepstack mergers)
    val normed =
      if preNorm4096 then
        val sh = shuffleMerge(x, grid, merge)
        val r = layerNorm(sh, w(s"$prefix.norm.weight"), w(s"$prefix.norm.bias"))
        sh.close(); r
      else
        val r = layerNorm(x, w(s"$prefix.norm.weight"), w(s"$prefix.norm.bias"))
        r.reshape(-1L, 4096L)
    val h1 = linear(normed, w(s"$prefix.linear_fc1.weight"), w(s"$prefix.linear_fc1.bias")); normed.close()
    val g = torch.gelu(h1); h1.close()
    val out = linear(g, w(s"$prefix.linear_fc2.weight"), w(s"$prefix.linear_fc2.bias")); g.close()
    out

  /** Run the vision tower on processor pixel values.
    * @param pix    [N, C*t*p*p] float (merge-block-major, C slowest) as produced
    *               by Qwen3VLProcessor / QwenVLImageProcessor
    * @param grid   [t,h,w] patch grid (t must be 1 for this test path)
    * @param weights cloned checkpoint tensors keyed by HF names (`model.visual.*`)
    * @return (main features [merged,2048], deepstack features after blocks 5/11/17)
    */
  def forward(pix: Tensor, grid: Array[Int], weights: Map[String, Tensor], dev: Device): (Tensor, Array[Tensor]) =
    require(grid.length == 3 && grid(0) == 1, s"single-image tower expects grid t=1, got ${grid.mkString(",")}")
    val merge = 2; val hidden = 1024; val heads = 16; val headDim = hidden / heads
    val inter = 4096
    // FP32 shadow weights: avoids BF16/Float mix in LayerNorm/add on this build.
    val shadowOwned = scala.collection.mutable.ArrayBuffer.empty[Tensor]
    val wF: Map[String, Tensor] = weights.map { case (k, v) =>
      var c: Tensor = v
      val wantCuda = dev != null && dev.`type`().intern() == torch.kCUDA().intern()
      if c.is_cuda() != wantCuda then { val m = c.to(dev, c.scalar_type()); if c != v then shadowOwned += c; c = m; shadowOwned += c }
      if c.scalar_type().intern() != ScalarType.Float.intern() then { val m = c.to(ScalarType.Float); if c != v then shadowOwned += c; c = m; shadowOwned += c }
      k -> c
    }
    def wt(k: String): Tensor =
      wF.getOrElse(k, throw new IllegalStateException(s"missing vision weight $k"))
    // 1) patch embed (Conv3d == matmul over flattened patch, WITH bias)
    val pw = wt("model.visual.patch_embed.proj.weight") // [1024,3,2,16,16]
    val feat = pix.size(1)
    println(f"[vit] pw absmax=${absmax(pw)}%.4f dtype=${pw.scalar_type()} cuda=${pw.is_cuda()} pixAbsmax=${absmax(pix)}%.4f pixDtype=${pix.scalar_type()} pixCuda=${pix.is_cuda()}")
    val pwMat0 = wt("model.visual.patch_embed.proj.weight").reshape(hidden.toLong, feat)
    val pwMat = pwMat0.contiguous(); pwMat0.close()
    println(f"[vit] pwMat absmax=${absmax(pwMat)}%.4f dtype=${pwMat.scalar_type()} cuda=${pwMat.is_cuda()} contig=${try pwMat.is_contiguous() catch case _: Throwable => false}")
    val pixF0 = if pix.scalar_type().intern() != ScalarType.Float.intern() then pix.to(ScalarType.Float) else pix
    val pixF = pixF0.contiguous(); if pixF0 != pix then pixF0.close()
    if pixF.is_cuda() then
      try
        val wtC = pwMat.t().contiguous()
        val refC = pixF.narrow(0L, 0L, 4L).mm(wtC)
        println(f"[vit] probe CUDA mm absmax=${absmax(refC)}%.4f row0sum=${{ val rs = refC.select(0L,0L).sum(); try rs.item_double() finally rs.close() }}%.4f")
        refC.close(); wtC.close()
      catch case e: Throwable => println(s"[vit] cuda probe failed: ${e.getMessage}")
    // CPU probe on first 4 rows (diagnoses CUDA mm garbage vs data garbage)
    try
      val cpuDev = new Device(torch.kCPU())
      val pwCpu = pwMat.to(cpuDev, ScalarType.Float)
      val pixCpu = pixF.narrow(0L, 0L, 4L).to(cpuDev, ScalarType.Float)
      val wtCpu = pwCpu.t().contiguous()
      val ref = pixCpu.mm(wtCpu)
      println(f"[vit] probe CPU ref absmax=${absmax(ref)}%.4f row0sum=${{ val rs = ref.select(0L,0L).sum(); try rs.item_double() finally rs.close() }}%.4f")
      ref.close(); wtCpu.close(); pixCpu.close(); pwCpu.close(); cpuDev.close()
    catch case e: Throwable => println(s"[vit] probe failed: ${e.getMessage}")
    var x = linear(pixF, pwMat, wt("model.visual.patch_embed.proj.bias"))
    if pixF != pix then pixF.close()
    pwMat.close()
    println(f"[vit] patch_embed shape=${shapeStr(x)} finite=${Tensors.isFiniteAll(x)} absmax=${absmax(x)}%.4f")
    // 2) + interpolated pos_embed
    println(f"[vit] posW absmax=${absmax(wt("model.visual.pos_embed.weight"))}%.4f finite=${Tensors.isFiniteAll(wt("model.visual.pos_embed.weight"))}")
    val pos = posEmbedInterp(wt("model.visual.pos_embed.weight"), grid, merge, dev)
    println(f"[vit] posInterp absmax=${absmax(pos)}%.4f finite=${Tensors.isFiniteAll(pos)}")
    val posD = if pos.scalar_type().intern() != x.scalar_type().intern() then { val m = pos.to(x.scalar_type()); pos.close(); m } else pos
    val x2 = x.add(posD); x.close(); posD.close(); x = x2
    println(f"[vit] +pos_embed finite=${Tensors.isFiniteAll(x)} absmax=${absmax(x)}%.4f")
    // 3) axial RoPE tables
    try
      val rw = weights.getOrElse("model.visual.blocks.0.norm1.weight", null)
      val sw = wt("model.visual.blocks.0.norm1.weight")
      val rb = weights.getOrElse("model.visual.blocks.0.norm1.bias", null)
      val sb = wt("model.visual.blocks.0.norm1.bias")
      println(f"[vit] rawNorm1W absmax=${if rw==null then -1.0 else absmax(rw)}%.6f dtype=${if rw==null then "null" else rw.scalar_type()} cuda=${if rw==null then false else rw.is_cuda()}")
      println(f"[vit] shadowNorm1W absmax=${absmax(sw)}%.6f dtype=${sw.scalar_type()} cuda=${sw.is_cuda()} shape=${shapeStr(sw)}")
      println(f"[vit] rawNorm1B absmax=${if rb==null then -1.0 else absmax(rb)}%.6f shadowB absmax=${absmax(sb)}%.6f")
      val qw = wt("model.visual.blocks.0.attn.qkv.weight")
      println(f"[vit] shadowQKV absmax=${absmax(qw)}%.6f shape=${shapeStr(qw)}")
    catch case e: Throwable => println(s"[vit] weight diag failed: ${e.getMessage}")
    val (cosT, sinT) = axialCosSin(grid, merge, headDim, dev)
    val deepIndexes = Array(5, 11, 17)
    val deepFeats = scala.collection.mutable.ArrayBuffer.empty[Tensor]
    val nPatches = x.size(0)
    var layer = 0
    while layer < 24 do
      val pfx = s"model.visual.blocks.$layer"
      // attn sub-block
      val hn1 = layerNorm(x, wt(s"$pfx.norm1.weight"), wt(s"$pfx.norm1.bias"))
      if layer==0 then println(f"[vit][L0] hn1 finite=${Tensors.isFiniteAll(hn1)} absmax=${absmax(hn1)}%.4f hn1dtype=${hn1.scalar_type()}")
      val qkv = linear(hn1, wt(s"$pfx.attn.qkv.weight"), wt(s"$pfx.attn.qkv.bias")); hn1.close()
      if layer==0 then println(f"[vit][L0] qkv finite=${Tensors.isFiniteAll(qkv)} absmax=${absmax(qkv)}%.4f")
      val qkvR = qkv.reshape(nPatches, 3L, heads.toLong, headDim.toLong); qkv.close()
      def splitQKV(k: Int): Tensor =
        val s = qkvR.narrow(1L, k.toLong, 1L).reshape(nPatches, heads.toLong, headDim.toLong)
        val p = s.permute(1L, 0L, 2L).contiguous().unsqueeze(0L); s.close(); p
      var q = splitQKV(0); var k = splitQKV(1); val v = splitQKV(2); qkvR.close()
      // axial RoPE in fp32, rotate-half
      val qf = q.to(ScalarType.Float); val kf = k.to(ScalarType.Float)
      val qr0 = qf.mul(cosT); val qrh = rotateHalf(qf); val qs = qrh.mul(sinT); qrh.close()
      val qr = qr0.add(qs); qr0.close(); qs.close(); qf.close()
      val kr0 = kf.mul(cosT); val krh = rotateHalf(kf); val ks = krh.mul(sinT); krh.close()
      val kr = kr0.add(ks); kr0.close(); ks.close(); kf.close()
      val q2 = qr.to(q.scalar_type()); qr.close(); q.close(); q = q2
      val k2 = kr.to(k.scalar_type()); kr.close(); k.close(); k = k2
      if layer==0 then println(f"[vit][L0] preSDPA q finite=${Tensors.isFiniteAll(q)} absmax=${absmax(q)}%.4f k finite=${Tensors.isFiniteAll(k)} absmax=${absmax(k)}%.4f v finite=${Tensors.isFiniteAll(v)} absmax=${absmax(v)}%.4f cos finite=${Tensors.isFiniteAll(cosT)} absmax=${absmax(cosT)}%.4f sin finite=${Tensors.isFiniteAll(sinT)} absmax=${absmax(sinT)}%.4f")
      val attn = torch.scaled_dot_product_attention(q, k, v)
      if layer==0 then println(f"[vit][L0] attn finite=${Tensors.isFiniteAll(attn)} absmax=${absmax(attn)}%.4f shape=${shapeStr(attn)}")
      q.close(); k.close(); v.close()
      // SDPA out [1,heads,N,hd] -> transpose to [1,N,heads,hd] -> [N,D]
      val attnT = attn.permute(0L, 2L, 1L, 3L); attn.close()
      val attnC = attnT.contiguous(); attnT.close()
      val attn2 = attnC.reshape(nPatches, hidden.toLong); attnC.close()
      val projOut = linear(attn2, wt(s"$pfx.attn.proj.weight"), wt(s"$pfx.attn.proj.bias")); attn2.close()
      if layer==0 then println(f"[vit][L0] projOut finite=${Tensors.isFiniteAll(projOut)} absmax=${absmax(projOut)}%.4f")
      val xAttn = x.add(projOut); x.close(); projOut.close(); x = xAttn
      if layer==0 then println(f"[vit][L0] xAttn finite=${Tensors.isFiniteAll(x)} absmax=${absmax(x)}%.4f")
      // mlp sub-block (GELU fc1/fc2)
      val hn2 = layerNorm(x, wt(s"$pfx.norm2.weight"), wt(s"$pfx.norm2.bias"))
      if layer==0 then println(f"[vit][L0] hn2 finite=${Tensors.isFiniteAll(hn2)} absmax=${absmax(hn2)}%.4f")
      val fc1 = linear(hn2, wt(s"$pfx.mlp.linear_fc1.weight"), wt(s"$pfx.mlp.linear_fc1.bias")); hn2.close()
      if layer==0 then println(f"[vit][L0] fc1 finite=${Tensors.isFiniteAll(fc1)} absmax=${absmax(fc1)}%.4f")
      val act = torch.gelu(fc1, "tanh"); fc1.close()
      if layer==0 then println(f"[vit][L0] gelu finite=${Tensors.isFiniteAll(act)} absmax=${absmax(act)}%.4f")
      val fc2 = linear(act, wt(s"$pfx.mlp.linear_fc2.weight"), wt(s"$pfx.mlp.linear_fc2.bias")); act.close()
      if layer==0 then println(f"[vit][L0] fc2 finite=${Tensors.isFiniteAll(fc2)} absmax=${absmax(fc2)}%.4f")
      val xNext = x.add(fc2); x.close(); fc2.close(); x = xNext
      if !Tensors.isFiniteAll(x) then throw new IllegalStateException(f"[vit] non-finite after block $layer absmax=${absmax(x)}")
      if layer == 0 || layer == 5 || layer == 11 || layer == 17 || layer == 23 then
        println(f"[vit] after block $layer finite=${Tensors.isFiniteAll(x)} absmax=${absmax(x)}%.4f")
      if deepIndexes.contains(layer) then
        val di = deepIndexes.indexOf(layer)
        val df = merger(true, x, s"model.visual.deepstack_merger_list.$di", wF, grid, merge)
        println(f"[vit] deepstack $di (after block $layer) shape=${shapeStr(df)} finite=${Tensors.isFiniteAll(df)} absmax=${absmax(df)}%.4f")
        deepFeats += df
      layer += 1
    cosT.close(); sinT.close()
    val mainF = merger(false, x, "model.visual.merger", wF, grid, merge); x.close()
    shadowOwned.foreach(t => try t.close() catch case _: Throwable => ())
    val main = if mainF.scalar_type().intern() != ScalarType.BFloat16.intern() then { val m = mainF.to(ScalarType.BFloat16); mainF.close(); m } else mainF
    (main, deepFeats.toArray)
