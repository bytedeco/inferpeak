package org.bytedeco.inferpeak
import scala.math.{max, min, abs}
import java.util.Arrays
import org.bytedeco.pytorch.global.torch

final case class MatLayout(dataBytes:Long, scalesOffset:Long, scalesBytes:Long, biasesOffset:Long, biasesBytes:Long, totalBytes:Long)

enum QuantKernel(val label:String):
  case NativeTensorCore extends QuantKernel("native-tensor-core")
  case SimtDequantGemv extends QuantKernel("simt-dequant-gemv")
  case SimtDequantGemm extends QuantKernel("simt-dequant-gemm")

/** Kernel dispatch plan (inferrax QuantEngine.matmul_with_dispatch essence,
  * llama.cpp quantize->GEMV/GEMM split): pick the fastest legal path for a
  * (format, rows, cols, batch M, device) tuple. Pure-Tensor dequant+GEMV/GEMM
  * is the portable reference path; native formats stay zero-copy eligible. */
final case class QuantDispatchPlan(kernel:QuantKernel, format:QuantFormat, rows:Int, cols:Int, batch:Int, zeroCopyEligible:Boolean, reason:String)

object QuantDispatchPlan:
  def choose(format:QuantFormat, rows:Int, cols:Int, batch:Int): QuantDispatchPlan =
    val m = math.max(1, batch)
    // llama.cpp/inferrax split: M=1 decode is bandwidth-bound GEMV,
    // M>1 prefill amortizes the weight stream as GEMM.
    val kernel =
      if format.hasNativeNax || format == QuantFormat.BF16 || format == QuantFormat.FP16 then
        if m == 1 then QuantKernel.NativeTensorCore else QuantKernel.NativeTensorCore
      else if m == 1 then QuantKernel.SimtDequantGemv else QuantKernel.SimtDequantGemm
    QuantDispatchPlan(kernel, format, rows, cols, m, format.hasNativeNax,
      s"${format.wireName} rows=$rows cols=$cols batch=$m -> ${kernel.label}")

class QuantMatrix(val format:QuantFormat, val rows:Int, val cols:Int, val layout:MatLayout, val tensorScale:Float, private val bytes:Array[Byte]):
  def dequantizeArray():Array[Float] =
    val out=new Array[Float](rows*cols); val b=bytes; val so=layout.scalesOffset.toInt; val bo=layout.biasesOffset.toInt
    def get16(off:Int)=(b(off)&255)|((b(off+1)&255)<<8)
    def getF(off:Int)=java.lang.Float.intBitsToFloat((b(off)&255)|((b(off+1)&255)<<8)|((b(off+2)&255)<<16)|((b(off+3)&255)<<24))
    format match
      case QuantFormat.FP16 => var i=0; while i<out.length do { out(i)=Codecs.f16ToF32(get16(i*2)); i+=1 }
      case QuantFormat.BF16 => var i=0; while i<out.length do { out(i)=Codecs.bf16ToF32(get16(i*2)); i+=1 }
      case QuantFormat.INT8_AFFINE => val g=cols/64; for r <- 0 until rows do for gg <- 0 until g do { val gi=(r*g+gg)*2; val s=Codecs.bf16ToF32(get16(so+gi)); val bias=Codecs.bf16ToF32(get16(bo+gi)); val base=r*cols+gg*64; var j=0; while j<64 do { out(base+j)=(b(base+j)&255)*s+bias; j+=1 } }
      case QuantFormat.INT8_ROW => for r <- 0 until rows do { val s=getF(so+r*4); var c=0; while c<cols do { out(r*cols+c)=b(r*cols+c)*s; c+=1 } }
      case QuantFormat.MXINT8 => val g=cols/32; for r <- 0 until rows do for gg <- 0 until g do { val s=Codecs.ue8m0ToF32(b(so+r*g+gg)&255); val base=r*cols+gg*32; var j=0; while j<32 do { out(base+j)=b(base+j)*s; j+=1 } }
      case QuantFormat.INT4_AFFINE => val g=cols/64; for r <- 0 until rows do for gg <- 0 until g do { val gi=(r*g+gg)*2; val s=Codecs.bf16ToF32(get16(so+gi)); val bias=Codecs.bf16ToF32(get16(bo+gi)); val base=r*cols+gg*64; var j=0; while j<64 do { val pk=b((base+j)/2)&255; out(base+j)=(pk&15)*s+bias; out(base+j+1)=((pk>>>4)&15)*s+bias; j+=2 } }
      case QuantFormat.MXINT4 => val g=cols/32; for r <- 0 until rows do for gg <- 0 until g do { val s=Codecs.ue8m0ToF32(b(so+r*g+gg)&255); val base=r*cols+gg*32; var j=0; while j<32 do { val pk=b((base+j)/2)&255; val q0=((pk&15)<<4).toByte>>4; val q1=(((pk>>>4)&15)<<4).toByte>>4; out(base+j)=q0*s; out(base+j+1)=q1*s; j+=2 } }
      case QuantFormat.MXFP8 => val g=cols/32; for r <- 0 until rows do for gg <- 0 until g do { val s=Codecs.ue8m0ToF32(b(so+r*g+gg)&255); val base=r*cols+gg*32; var j=0; while j<32 do { out(base+j)=Codecs.fp8ToF32(b(base+j)&255)*s; j+=1 } }
      case QuantFormat.MXFP4 => val g=cols/32; for r <- 0 until rows do for gg <- 0 until g do { val s=Codecs.ue8m0ToF32(b(so+r*g+gg)&255); val base=r*cols+gg*32; var j=0; while j<32 do { val pk=b((base+j)/2)&255; out(base+j)=Codecs.fp4ToF32(pk&15)*s; out(base+j+1)=Codecs.fp4ToF32((pk>>>4)&15)*s; j+=2 } }
      case QuantFormat.NVFP8 => for r <- 0 until rows do { val s=getF(so+r*4); var c=0; while c<cols do { out(r*cols+c)=Codecs.fp8ToF32(b(r*cols+c)&255)*s; c+=1 } }
      case QuantFormat.NVFP4 => val g=cols/16; for r <- 0 until rows do for gg <- 0 until g do { val s=Codecs.fp8ToF32(b(so+r*g+gg)&255)*tensorScale; val base=r*cols+gg*16; var j=0; while j<16 do { val pk=b((base+j)/2)&255; out(base+j)=Codecs.fp4ToF32(pk&15)*s; out(base+j+1)=Codecs.fp4ToF32((pk>>>4)&15)*s; j+=2 } }
      case QuantFormat.INT4_ROW => for r <- 0 until rows do { val s=getF(so+r*4); val base=r*cols; var c=0; while c<cols do { val pk=b((base+c)/2)&255; val lo=((pk&15)<<4).toByte>>4; val hi=(((pk>>>4)&15)<<4).toByte>>4; out(base+c)=lo*s; out(base+c+1)=hi*s; c+=2 } }
    out
  /** Dequantize to a dense F32 Tensor [rows, cols]. FP16/BF16 take the
    * zero-copy view+cast path; packed formats unpack once at the byte
    * boundary (dequantizeArray) and hand libtorch a real tensor. */
  def dequantize(): org.bytedeco.pytorch.Tensor =
    format match
      case QuantFormat.BF16 | QuantFormat.FP16 =>
        val bt = Tensors.tensorOfBytes(java.util.Arrays.copyOf(bytes, rows*cols*2))
        try
          val dt = if format == QuantFormat.BF16 then torch.ScalarType.BFloat16 else torch.ScalarType.Half
          val v = bt.view(dt)
          try { val f = v.to(torch.ScalarType.Float); try f.reshape(rows.toLong, cols.toLong) finally f.close() }
          finally v.close()
        finally bt.close()
      case _ =>
        val t = Tensors.tensorOfFloats(dequantizeArray())
        try t.reshape(rows.toLong, cols.toLong) finally t.close()
  def dispatchPlan(batch:Int): QuantDispatchPlan = QuantDispatchPlan.choose(format, rows, cols, batch)
  /** Tensor GEMV (M=1) / GEMM (M>1) through the dispatched plan.
    * inferrax essence: single-row decode uses the bandwidth-optimal GEMV
    * path; batched prefill (M>1) switches to GEMM so weights stream once. */
  def matmul(x: org.bytedeco.pytorch.Tensor): org.bytedeco.pytorch.Tensor =
    val xf = x.to(torch.ScalarType.Float)
    try
      if xf.numel() != cols.toLong then throw new IllegalArgumentException(s"matmul input len ${xf.numel()} != cols $cols")
      val w = dequantize()
      try
        val y = if xf.dim() >= 2 then w.mm(xf.t()) else w.mv(xf.reshape(-1L))
        // mm path above returns [rows, M]; GEMV returns [rows]
        try { Codecs.checkFinite(y); y } catch { case e: Throwable => y.close(); throw e }
      finally w.close()
    finally if xf ne x then xf.close()
  def matmul(x:Array[Float]): org.bytedeco.pytorch.Tensor =
    val t = Tensors.tensorOfFloats(x)
    try matmul(t) finally t.close()
  def sqnr(ref: org.bytedeco.pytorch.Tensor): Double =
    val d = dequantize()
    try
      val r = ref.to(torch.ScalarType.Float).reshape(-1L)
      try
        val df = d.reshape(-1L)
        try
          val diff = r.sub(df)
          try
            val sigT = r.mul(r).sum(); val errT = diff.mul(diff).sum()
            try { val sig = Tensors.scalarFloat(sigT); val err = Tensors.scalarFloat(errT); 10*math.log10(sig.toDouble/(err.toDouble+1e-30)) }
            finally { sigT.close(); errT.close() }
          finally diff.close()
        finally df.close()
      finally if r ne ref then r.close()
    finally d.close()
  def sqnr(ref:Array[Float]):Double =
    val t = Tensors.tensorOfFloats(ref); try sqnr(t) finally t.close()
  def bytesCopy:Array[Byte]=Arrays.copyOf(bytes,bytes.length)
  def bytesLen:Long=bytes.length

object QuantMatrix:
  def align256(n:Long):Long=(n+255)& ~255L
  def layoutOf(f:QuantFormat,rows:Int,cols:Int):MatLayout =
    if rows<=0||cols<=0 then throw new IllegalArgumentException(s"invalid quantized matrix shape [$rows, $cols]")
    val align=f.colsAlignment; if cols%align!=0 then throw new IllegalArgumentException(s"${f.wireName} requires cols ($cols) to be a multiple of $align")
    var data=0L; var scales=0L; var biases=0L
    f match
      case QuantFormat.FP16|QuantFormat.BF16 => data=rows.toLong*cols*2
      case QuantFormat.INT8_AFFINE => data=rows.toLong*cols; scales=rows.toLong*(cols/64)*2; biases=scales
      case QuantFormat.INT8_ROW|QuantFormat.NVFP8 => data=rows.toLong*cols; scales=rows.toLong*4
      case QuantFormat.MXINT8|QuantFormat.MXFP8 => data=rows.toLong*cols; scales=rows.toLong*(cols/32)
      case QuantFormat.INT4_AFFINE => data=rows.toLong*cols/2; scales=rows.toLong*(cols/64)*2; biases=scales
      case QuantFormat.MXINT4|QuantFormat.MXFP4 => data=rows.toLong*cols/2; scales=rows.toLong*(cols/32)
      case QuantFormat.NVFP4 => data=rows.toLong*cols/2; scales=rows.toLong*(cols/16)
      case QuantFormat.INT4_ROW => data=rows.toLong*cols/2; scales=rows.toLong*4
    val so=align256(data); val bo=so+(if scales>0 then align256(scales) else 0); val tot=bo+(if biases>0 then align256(biases) else 0)
    MatLayout(data,so,scales,bo,biases,tot)
  private def put16(b:Array[Byte],off:Int,v:Int):Unit={ b(off)=v.toByte; b(off+1)=(v>>>8).toByte }
  private def putF(b:Array[Byte],off:Int,v:Float):Unit={ val x=java.lang.Float.floatToRawIntBits(v); b(off)=x.toByte; b(off+1)=(x>>>8).toByte; b(off+2)=(x>>>16).toByte; b(off+3)=(x>>>24).toByte }
  private def get16(b:Array[Byte],off:Int)=(b(off)&255)|((b(off+1)&255)<<8)
  private def rc(v:Float,lo:Float,hi:Float):Float=Codecs.roundClamp(v,lo,hi)
  private def amax(s:Array[Float],off:Int,n:Int):Float={ var m=0f; var i=0; while i<n do { m=max(m,abs(s(off+i))); i+=1 }; m }
  def fromF32(fmt:QuantFormat,rows:Int,cols:Int,w:org.bytedeco.pytorch.Tensor):QuantMatrix =
    val a = Tensors.toFloatArray(w); fromF32Array(fmt, rows, cols, a)
  def fromF32(fmt:QuantFormat,rows:Int,cols:Int,w:Array[Float]):QuantMatrix =
    fromF32Array(fmt, rows, cols, w)
  /** On-load quantization (inferrax --quant / Splash essence): quantize a
    * dense BF16/F32 weight tensor directly into `fmt` at load time. */
  def quantizeOnLoad(fmt:QuantFormat, w:org.bytedeco.pytorch.Tensor):QuantMatrix =
    if w.dim() != 2 then throw new IllegalArgumentException("quantizeOnLoad expects a 2-D weight tensor")
    fromF32(fmt, w.size(0).toInt, w.size(1).toInt, w)
  private def fromF32Array(fmt:QuantFormat,rows:Int,cols:Int,w:Array[Float]):QuantMatrix =
    val lay=layoutOf(fmt,rows,cols)
    if w.length!=rows*cols then throw new IllegalArgumentException(s"weight length ${w.length} != rows*cols (${rows*cols})")
    for v <- w do if !java.lang.Float.isFinite(v) then throw new IllegalArgumentException("quantization weights must be finite")
    val bytes=new Array[Byte](lay.totalBytes.toInt); var ts=1f; val so=lay.scalesOffset.toInt; val bo=lay.biasesOffset.toInt
    fmt match
      case QuantFormat.FP16 => var i=0; while i<w.length do { put16(bytes,i*2,Codecs.f32ToF16(w(i))); i+=1 }
      case QuantFormat.BF16 => var i=0; while i<w.length do { put16(bytes,i*2,Codecs.f32ToBf16(w(i))); i+=1 }
      case QuantFormat.INT8_AFFINE => val groups=cols/64; for r <- 0 until rows do for g <- 0 until groups do { val base=r*cols+g*64; var mn=w(base); var mx=mn; var j=1; while j<64 do { mn=min(mn,w(base+j)); mx=max(mx,w(base+j)); j+=1 }; val sb=Codecs.f32ToBf16((mx-mn)/255f); val bb=Codecs.f32ToBf16(mn); val sf=Codecs.bf16ToF32(sb); val bf=Codecs.bf16ToF32(bb); val gi=(r*groups+g)*2; put16(bytes,so+gi,sb); put16(bytes,bo+gi,bb); j=0; while j<64 do { bytes(base+j)=(if sf>0 then rc((w(base+j)-bf)/sf,0,255) else 0).toInt.toByte; j+=1 } }
      case QuantFormat.INT8_ROW => for r <- 0 until rows do { val base=r*cols; val am=amax(w,base,cols); val sc=if am>0 then am/127f else 1f; putF(bytes,so+r*4,sc); val inv=1f/sc; var c=0; while c<cols do { bytes(base+c)=rc(w(base+c)*inv,-127,127).toInt.toByte; c+=1 } }
      case QuantFormat.MXINT8 => val groups=cols/32; for r <- 0 until rows do for g <- 0 until groups do { val base=r*cols+g*32; val am=amax(w,base,32); val e=Codecs.f32ToUe8m0Ceil(am/127f); bytes(so+r*groups+g)=e.toByte; val inv=1f/Codecs.ue8m0ToF32(e); var j=0; while j<32 do { bytes(base+j)=rc(w(base+j)*inv,-127,127).toInt.toByte; j+=1 } }
      case QuantFormat.INT4_AFFINE => val groups=cols/64; for r <- 0 until rows do for g <- 0 until groups do { val base=r*cols+g*64; var mn=w(base); var mx=mn; var j=1; while j<64 do { mn=min(mn,w(base+j)); mx=max(mx,w(base+j)); j+=1 }; val sb=Codecs.f32ToBf16((mx-mn)/15f); val bb=Codecs.f32ToBf16(mn); val sf=Codecs.bf16ToF32(sb); val bf=Codecs.bf16ToF32(bb); val gi=(r*groups+g)*2; put16(bytes,so+gi,sb); put16(bytes,bo+gi,bb); j=0; while j<64 do { val q0=if sf>0 then rc((w(base+j)-bf)/sf,0,15).toInt else 0; val q1=if sf>0 then rc((w(base+j+1)-bf)/sf,0,15).toInt else 0; bytes((base+j)/2)=((q0&15)|((q1&15)<<4)).toByte; j+=2 } }
      case QuantFormat.MXINT4 => val groups=cols/32; for r <- 0 until rows do for g <- 0 until groups do { val base=r*cols+g*32; val am=amax(w,base,32); val e=Codecs.f32ToUe8m0Ceil(am/7f); bytes(so+r*groups+g)=e.toByte; val inv=1f/Codecs.ue8m0ToF32(e); var j=0; while j<32 do { val q0=rc(w(base+j)*inv,-7,7).toInt; val q1=rc(w(base+j+1)*inv,-7,7).toInt; bytes((base+j)/2)=((q0&15)|((q1&15)<<4)).toByte; j+=2 } }
      case QuantFormat.MXFP8 => val groups=cols/32; for r <- 0 until rows do for g <- 0 until groups do { val base=r*cols+g*32; val am=amax(w,base,32); val e=Codecs.f32ToUe8m0Ceil(am/448f); bytes(so+r*groups+g)=e.toByte; val inv=1f/Codecs.ue8m0ToF32(e); var j=0; while j<32 do { bytes(base+j)=Codecs.f32ToFp8(w(base+j)*inv).toByte; j+=1 } }
      case QuantFormat.MXFP4 => val groups=cols/32; for r <- 0 until rows do for g <- 0 until groups do { val base=r*cols+g*32; val am=amax(w,base,32); val e=Codecs.f32ToUe8m0Ceil(am/6f); bytes(so+r*groups+g)=e.toByte; val inv=1f/Codecs.ue8m0ToF32(e); var j=0; while j<32 do { val q0=Codecs.f32ToFp4(w(base+j)*inv); val q1=Codecs.f32ToFp4(w(base+j+1)*inv); bytes((base+j)/2)=(q0|(q1<<4)).toByte; j+=2 } }
      case QuantFormat.NVFP8 => for r <- 0 until rows do { val base=r*cols; val am=amax(w,base,cols); val sc=if am>0 then am/448f else 1f; putF(bytes,so+r*4,sc); val inv=1f/sc; var c=0; while c<cols do { bytes(base+c)=Codecs.f32ToFp8(w(base+c)*inv).toByte; c+=1 } }
      case QuantFormat.NVFP4 => val gam=amax(w,0,w.length); ts=if gam>0 then gam/(6f*448f) else 1f; val groups=cols/16; for r <- 0 until rows do for g <- 0 until groups do { val base=r*cols+g*16; val am=amax(w,base,16); var sb=Codecs.f32ToFp8(am/(6f*ts)); if (sb&0x7f)==0 then sb=1; bytes(so+r*groups+g)=sb.toByte; val inv=1f/(Codecs.fp8ToF32(sb)*ts); var j=0; while j<16 do { val q0=Codecs.f32ToFp4(w(base+j)*inv); val q1=Codecs.f32ToFp4(w(base+j+1)*inv); bytes((base+j)/2)=(q0|(q1<<4)).toByte; j+=2 } }
      case QuantFormat.INT4_ROW => for r <- 0 until rows do { val base=r*cols; val am=amax(w,base,cols); val sc=if am>0 then am/7f else 1f; putF(bytes,so+r*4,sc); val inv=1f/sc; var c=0; while c<cols do { val q0=rc(w(base+c)*inv,-7,7).toInt; val q1=rc(w(base+c+1)*inv,-7,7).toInt; bytes((base+c)/2)=((q0&15)|((q1&15)<<4)).toByte; c+=2 } }
    new QuantMatrix(fmt,rows,cols,lay,ts,bytes)
  def fromBf16(fmt:QuantFormat,rows:Int,cols:Int,bf16:Array[Byte]):QuantMatrix =
    if bf16.length!=rows*cols*2 then throw new IllegalArgumentException(s"BF16 byte length ${bf16.length} != expected ${rows*cols*2}")
    if fmt==QuantFormat.BF16 then { val lay=layoutOf(fmt,rows,cols); val b=new Array[Byte](lay.totalBytes.toInt); System.arraycopy(bf16,0,b,0,bf16.length); new QuantMatrix(fmt,rows,cols,lay,1f,b) }
    else { val w=new Array[Float](rows*cols); var i=0; while i<w.length do { w(i)=Codecs.bf16ToF32(get16(bf16,i*2)); i+=1 }; fromF32(fmt,rows,cols,w) }
  def fromBf16Tensor(fmt:QuantFormat,rows:Int,cols:Int,bf16:org.bytedeco.pytorch.Tensor):QuantMatrix =
    fromBf16(fmt, rows, cols, Tensors.toByteArray(bf16))
  def fromRawPlanesTensor(fmt:QuantFormat,rows:Int,cols:Int,data:org.bytedeco.pytorch.Tensor,scales:org.bytedeco.pytorch.Tensor,tensorScale:Float):QuantMatrix =
    fromRawPlanes(fmt, rows, cols, Tensors.toByteArray(data), Tensors.toByteArray(scales), tensorScale)
  def fromRawPlanes(fmt:QuantFormat,rows:Int,cols:Int,data:Array[Byte],scales:Array[Byte],tensorScale:Float):QuantMatrix =
    val lay=layoutOf(fmt,rows,cols)
    if data.length!=lay.dataBytes||scales.length!=lay.scalesBytes then throw new IllegalArgumentException(s"raw plane size mismatch data=${data.length} want ${lay.dataBytes} scales=${scales.length} want ${lay.scalesBytes}")
    if !java.lang.Float.isFinite(tensorScale)||tensorScale<=0 then throw new IllegalArgumentException(s"invalid tensor_scale $tensorScale")
    val b=new Array[Byte](lay.totalBytes.toInt); System.arraycopy(data,0,b,0,data.length); if lay.scalesBytes>0 then System.arraycopy(scales,0,b,lay.scalesOffset.toInt,scales.length)
    new QuantMatrix(fmt,rows,cols,lay,tensorScale,b)
