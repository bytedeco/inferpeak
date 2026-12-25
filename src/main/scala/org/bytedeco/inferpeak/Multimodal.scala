package org.bytedeco.inferpeak

import org.bytedeco.pytorch.{Device, Scalar, Tensor}
import org.bytedeco.pytorch.global.torch
import org.bytedeco.pytorch.global.torch.ScalarType

/** End-to-end multimodal glue (Tensor-first). */
object Multimodal:

  def positionTable(promptLen: Int, spans: Array[ImageSpan], mergeSize: Int, section: Array[Int], interleaved: Boolean, rotaryPairs: Int, dev: Device = null): PromptMultimodal =
    val pm = PromptMultimodal.build(promptLen, spans, mergeSize, section, interleaved, rotaryPairs)
    if dev == null || dev.is_cpu() then pm
    else
      val moved = pm.positions.to(dev, pm.positions.scalar_type())
      val axMoved = pm.axisBits.to(dev, pm.axisBits.scalar_type())
      pm.close()
      new PromptMultimodal(moved, pm.ropeDelta, axMoved, pm.spans)

  /** cos/sin [3,1,T,headDim] from positions [T,3] or [3,T]. Caller closes both. */
  def mropeCosSin(positionsT3: Tensor, theta: Double, headDim: Int): (Tensor, Tensor) =
    if !(positionsT3.dim() == 2 && (positionsT3.size(1) == 3L || positionsT3.size(0) == 3L)) then
      throw new IllegalArgumentException(s"positions must be [T,3] or [3,T], got ${Tensors.shapeOf(positionsT3).mkString("x")}")
    val pos: Tensor =
      if positionsT3.size(1) == 3L then positionsT3.permute(1L, 0L).unsqueeze(1L)
      else positionsT3.unsqueeze(1L).clone()
    try
      val dev = pos.device()
      val half = (headDim / 2).toLong
      val opts = Tensors.f32Options(dev)
      val idx = try torch.arange(new Scalar(0L), new Scalar(half), new Scalar(1L), opts) finally opts.close()
      try
        val freq = idx.mul(new Scalar(2.0)).div(new Scalar(headDim.toDouble)); idx.close()
        val invFreq = freq.neg().mul(new Scalar(math.log(theta))).exp(); freq.close()
        try
          val pf = pos.to(ScalarType.Float).unsqueeze(3L)
          try
            val angles = pf.mul(invFreq.reshape(1L, 1L, 1L, half)); pf.close()
            try
              val emb = Tensors.cat(Seq(angles, angles.clone()), 3L); angles.close()
              try (emb.cos(), emb.sin()) finally emb.close()
            finally {}
          finally {}
        finally invFreq.close()
      finally {}
    finally pos.close()

  /** Scatter modality embeddings into a clone of textEmb [T,H]. Caller closes result. */
  def scatterEmbeddings(textEmb: Tensor, modEmb: Tensor, offset: Int): Tensor =
    val out = textEmb.clone()
    try
      val n = modEmb.size(0)
      val idxCpu = Tensors.arangeLong(n)
      var idx: Tensor =
        if out.is_cuda() then { val m = idxCpu.to(out.device(), out.scalar_type()); idxCpu.close(); m } else idxCpu
      try
        val flatIdx = idx.reshape(-1L).add(new Scalar(offset.toDouble))
        try
          var src: Tensor = modEmb.to(out.scalar_type())
          if src.is_cuda() != out.is_cuda() then { val m = src.to(out.device(), out.scalar_type()); src.close(); src = m }
          try out.index_copy_(0L, flatIdx, src) finally src.close()
          out
        finally flatIdx.close()
      finally {}
    finally {}

  def mergeEmbeddings(textEmb: Tensor, imageEmb: Tensor, imageSpan: ImageSpan, audioEmb: Tensor, audioSpan: ImageSpan): Tensor =
    var cur = textEmb.clone()
    if imageEmb != null && imageSpan != null then
      val next = scatterEmbeddings(cur, imageEmb, imageSpan.start); cur.close(); cur = next
    if audioEmb != null && audioSpan != null then
      val next2 = scatterEmbeddings(cur, audioEmb, audioSpan.start); cur.close(); cur = next2
    cur

  def modalityTokens(spans: Array[ImageSpan]): Int = spans.map(_.nTokens).sum
