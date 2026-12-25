package org.bytedeco.inferpeak

import org.bytedeco.pytorch.{Device, Scalar, Tensor}
import org.bytedeco.pytorch.global.torch
import org.bytedeco.pytorch.global.torch.ScalarType
import org.bytedeco.pytorch.nn.Functional

/** Audio tensor plumbing (Tensor-first), Whisper/Qwen-Audio style front-end:
  *
  * waveform Float tensor [N] (or [1,N])
  *   -> framing via unfold + hann_window
  *   -> rFFT magnitude^2 [frames, fftBins]
  *   -> mel filterbank matmul [frames, nMel]
  *   -> log10 clamp  (log-mel spectrogram)
  *   -> conv1d stem (stride/downsample) + linear projection to LLM hidden
  *
  * All stages are torch ops on device tensors; host code only validates
  * lengths/sample-rates. Mel filterbank is built with tensor clamp ops
  * (2595*log10(1+f/700) scale), matching librosa/htk conventions.
  */
object Audio:
  val defaultSampleRate = 16000
  val defaultNfft = 400
  val defaultHop = 160
  val defaultNMel = 80

  /** Mel filterbank [nMel, nBins] for `sampleRate`, `nfft` (bins = nfft/2+1), fmin..fmax=sr/2. Caller closes. */
  def melFilterbank(nMel: Int, nfft: Int, sampleRate: Int, fmin: Double = 0.0, fmax: Double = -1.0): Tensor =
    if nMel <= 0 || nfft <= 0 || sampleRate <= 0 then throw new IllegalArgumentException("invalid mel params")
    val hi = if fmax < 0 then sampleRate / 2.0 else math.min(fmax, sampleRate / 2.0)
    val nBins = nfft / 2 + 1
    def hz2mel(f: Double): Double = 2595.0 * math.log10(1.0 + f / 700.0)
    def mel2hz(m: Double): Double = 700.0 * (math.pow(10.0, m / 2595.0) - 1.0)
    val lo = hz2mel(fmin); val hiM = hz2mel(hi)
    val melPts = Array.tabulate(nMel + 2)(i => mel2hz(lo + (hiM - lo) * i / (nMel + 1)))
    val binHz = Array.tabulate(nBins)(i => i.toDouble * sampleRate / nfft)
    val bins = Tensors.tensorOfDoubles(binHz).reshape(1L, nBins.toLong)
    try
      val left = Tensors.tensorOfDoubles(melPts.take(nMel)).reshape(nMel.toLong, 1L)
      val center = Tensors.tensorOfDoubles(melPts.drop(1).dropRight(1)).reshape(nMel.toLong, 1L)
      val right = Tensors.tensorOfDoubles(melPts.drop(2)).reshape(nMel.toLong, 1L)
      try
        val eps = new Scalar(1e-12)
        val d1 = center.sub(left); val c1 = d1.clamp_min(eps); d1.close()
        val rise0 = bins.sub(left); val rise = rise0.div(c1); rise0.close(); c1.close()
        val d2 = right.sub(center); val c2 = d2.clamp_min(eps); d2.close(); eps.close()
        val fall0 = right.sub(bins); val fall = fall0.div(c2); fall0.close(); c2.close()
        val m0 = torch.minimum(rise, fall); rise.close(); fall.close()
        val m = m0.clamp_min(new Scalar(0.0)); m0.close()
        try
          val widths = Array.tabulate(nMel)(i => melPts(i + 2) - melPts(i))
          val wT = Tensors.tensorOfDoubles(widths).reshape(nMel.toLong, 1L)
          try
            val denom = wT.clamp_min(new Scalar(1e-12))
            val inv = denom.reciprocal(); denom.close()
            val scaled = inv.mul(new Scalar(2.0)); inv.close()
            try m.mul(scaled) finally scaled.close()
          finally wT.close()
        finally m.close()
      finally { left.close(); center.close(); right.close() }
    finally bins.close()

  /** Frame a waveform [N] into [frames, nfft] overlapping windows (center-padded by nfft/2 zero pad). Caller closes. */
  def frameWaveform(wave: Tensor, nfft: Int, hop: Int): Tensor =
    val w = wave.to(ScalarType.Float).reshape(-1L)
    try
      val pad = nfft / 2
      val padded = if pad > 0 then Functional.pad(w, Array(pad.toLong, pad.toLong), "constant", 0.0) else w.clone()
      try
        val wopts = new org.bytedeco.pytorch.TensorOptions(padded.scalar_type())
        wopts.device(new org.bytedeco.pytorch.DeviceOptional(padded.device()))
        val win = try torch.hann_window(nfft.toLong, wopts) finally wopts.close()
        try
          val u = padded.unfold(0L, nfft.toLong, hop.toLong)
          try u.mul(win) finally u.close()
        finally win.close()
      finally padded.close()
    finally w.close()

  /** Power spectrum [frames, nfft/2+1] via rFFT. Caller closes result. */
  def powerSpectrum(frames: Tensor): Tensor =
    val spec = torch.fft_rfft(frames, new org.bytedeco.pytorch.LongOptional(), -1L, new org.bytedeco.pytorch.StringViewOptional())
    try
      val mag = spec.abs()
      try mag.pow(new Scalar(2.0)) finally mag.close()
    finally spec.close()

  /** Log-mel spectrogram [frames, nMel] = log10(melPower + 1e-10). Caller closes. */
  def logMel(wave: Tensor, sampleRate: Int, nfft: Int, hop: Int, nMel: Int, filter: Tensor = null): Tensor =
    val framed = frameWaveform(wave, nfft, hop)
    try
      val power = powerSpectrum(framed)
      try
        val fb0 = if filter != null then filter else melFilterbank(nMel, nfft, sampleRate)
        val fb = if fb0.scalar_type().intern() != ScalarType.Float.intern() then { val m = fb0.to(ScalarType.Float); if fb0 != filter then fb0.close(); m } else fb0
        try
          val mel = power.mm(fb.t())
          try
            val shifted = mel.add(new Scalar(1e-10))
            try
              val lg = shifted.log10(); shifted.close(); lg
            finally {}
          finally mel.close()
        finally if filter == null then fb.close()
      finally power.close()
    finally framed.close()

  /** Linear resample of 1-D waveform to `targetLen` samples (align_corners=False). Caller closes. */
  def resampleLinear(wave: Tensor, targetLen: Int): Tensor =
    val x = wave.to(ScalarType.Float).reshape(1L, 1L, -1L)
    try
      val y = Functional.interpolate(x, Array(targetLen.toLong), "linear", false)
      try y.reshape(-1L) finally y.close()
    finally x.close()

  /** Conv1d stem over log-mel frames: input [B, inCh, T] (use frames.t()). Caller closes result.
    * weight [outCh, inCh, k], bias [outCh] or null. */
  def conv1dStem(x: Tensor, weight: Tensor, bias: Tensor, stride: Int, padding: Int): Tensor =
    val b = if bias == null then Tensors.zeros(Array(weight.size(0)), ScalarType.Float, null) else bias
    try Functional.conv1d(x, weight, b, Array(stride.toLong), Array(padding.toLong), Array(1L), 1L)
    finally if bias == null then b.close()

  /** Project audio frames [T, inDim] to LLM hidden via linear weight [hidden, inDim]. Caller closes floats result. */
  def projectFrames(frames: Tensor, weight: Tensor, bias: Tensor = null): Tensor =
    if bias == null then Functional.linear(frames, weight) else Functional.linear(frames, weight, bias)
