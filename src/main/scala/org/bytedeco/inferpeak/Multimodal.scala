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

  /** HF `Qwen3VLTextRotaryEmbedding.apply_interleaved_mrope` (transformers
    * 4.57, config `mrope_interleaved=true`, section [24,20,20]): freqs are
    * recomposed by STRIDING, not contiguous chunks. Starting from the
    * temporal axis, for axis a=1 (H) dims {1,4,7,...} below section[1]*3 and
    * for axis a=2 (W) dims {2,5,8,...} below section[2]*3 are replaced by
    * that axis; all other dims (incl. 60..63 here) stay temporal. This
    * corrects JavaCPP `ModelingRope.applyMrope`, which merges contiguous
    * sections ([TTT...HHH...WWW]) — wrong layout for Qwen3-VL.
    * @param positions [T,3] int64 (temporal,height,width)
    * @return (cos, sin) each [1,1,T,headDim] fp32. Passing these to
    *         `forwardWithRope` takes the plain `applyWithCosSin` branch
    *         (leading dim is batch 1, not 3). Caller closes both. */
  def interleavedMropeCosSin(positions: Tensor, theta: Double, headDim: Int, section: Array[Int]): (Tensor, Tensor) =
    require(positions.dim() == 2 && positions.size(1) == 3L, s"positions must be [T,3], got ${Tensors.shapeOf(positions).mkString("x")}")
    require(section.length == 3, s"mrope section must have 3 entries, got ${section.mkString(",")}")
    require(section.sum * 2 == headDim, s"mrope section sum*2=${section.sum * 2} != headDim=$headDim")
    // Compute the whole table on CPU (arange device binding is unreliable
    // on this JavaCPP build), then move the finished cos/sin to the
    // positions' device at the end.
    val targetDev = positions.device()
    val cpuDev = new Device(torch.kCPU())
    val posCpu = positions.to(cpuDev, positions.scalar_type())
    val pos3Owned = if posCpu != positions then posCpu.permute(1L, 0L) else positions.permute(1L, 0L)
    val pos3 = pos3Owned
    try
      val dev = cpuDev
      val tLen = pos3.size(1)
      val half = headDim / 2
      val opts = Tensors.f32Options(dev)
      val idx = try torch.arange(new Scalar(0L), new Scalar(half.toLong), new Scalar(1L), opts) finally opts.close()
      val freq = idx.mul(new Scalar(2.0)).div(new Scalar(headDim.toDouble)); idx.close()
      val invFreq = freq.neg().mul(new Scalar(math.log(theta))).exp(); freq.close()
      try
        val pf = pos3.to(ScalarType.Float).unsqueeze(2L) // [3,T,1]
        try
          val angles = pf.mul(invFreq.reshape(1L, 1L, half.toLong)) // [3,T,half]
          try
            var merged = angles.select(0L, 0L).clone() // [T,half] temporal
            try
              var axis = 1
              while axis < 3 do
                val len = section(axis) * 3
                val cols = (axis until len by 3).filter(_ < half).toArray
                if cols.nonEmpty then
                  val srcAxis = angles.select(0L, axis.toLong) // [T,half]
                  try
                    val colIdx = Tensors.tensorOfLongs(cols.map(_.toLong), dev)
                    try
                      val picked = srcAxis.index_select(1L, colIdx) // [T,k]
                      try merged.index_copy_(1L, colIdx, picked)
                      finally picked.close()
                    finally colIdx.close()
                  finally srcAxis.close()
                axis += 1
              val emb = Tensors.cat(Seq(merged, merged.clone()), 1L); merged.close() // [T,headDim]
              val cosT = emb.cos().reshape(1L, 1L, tLen, headDim.toLong)
              val sinT = emb.sin().reshape(1L, 1L, tLen, headDim.toLong)
              emb.close()
              val cosD = if targetDev != null && !targetDev.is_cpu() then { val m = cosT.to(targetDev, ScalarType.Float); cosT.close(); m } else cosT
              val sinD = if targetDev != null && !targetDev.is_cpu() then { val m = sinT.to(targetDev, ScalarType.Float); sinT.close(); m } else sinT
              (cosD, sinD)
          finally angles.close()
        finally pf.close()
      finally invFreq.close()
    finally { pos3.close(); if posCpu != positions then posCpu.close(); cpuDev.close() }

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
