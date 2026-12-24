package org.bytedeco.inferpeak
import scala.collection.mutable.ArrayBuffer
import org.bytedeco.pytorch.Tensor

final case class MoeShape(width:Int,hidden:Int,experts:Int,topK:Int)
/** MoE fixture weights: router/scales are Tensors; `packed` is the raw
  * MXINT4 nibble plane — the documented checkpoint byte boundary. */
final case class MoeWeights(router:Tensor,packed:Array[Byte],scales:Tensor)

object Fixture {
  private def nextBits(state:Array[Int]):Int = {
    var x=state(0); x^=x<<13; x^=x>>17; x^=x<<5; state(0)=x; x
  }
  private def sample(state:Array[Int]):Float = { ((nextBits(state)>>>21).toFloat*(1f/1024f))-1f }
  def fixture(shape:MoeShape):(MoeWeights,Tensor) = {
    val width=shape.width; val hidden=shape.hidden; val experts=shape.experts
    val matrixLen=width*hidden
    val state=Array(0xcafef00d.toInt)
    val input=Array.tabulate(width)(_=>sample(state))
    val routerNorm=(1.0/math.sqrt(width.toDouble)).toFloat
    val router=Array.tabulate(experts*width)(_=>sample(state)*routerNorm)
    val packedLen=experts*3*matrixLen/2
    val packed=new Array[Byte](packedLen); var pi=0; var k=0
    while (k<packedLen/4) { val bits=nextBits(state); var b=0; while (b<4) { packed(pi)=(bits>>(8*b)).toByte; pi+=1; b+=1 }; k+=1 }
    val groupsPerMatrix=matrixLen/32
    val scales=ArrayBuffer.empty[Float]
    val downNorm=(1.0/math.sqrt(hidden.toDouble)).toFloat
    var e=0
    while (e<experts) {
      for (norm <- Array(routerNorm,routerNorm,downNorm)) {
        var g=0
        while (g<groupsPerMatrix) { scales+=((0.18f+0.04f*sample(state))*norm); g+=1 }
      }
      e+=1
    }
    (MoeWeights(Tensors.tensorOfFloats(router),packed,Tensors.tensorOfFloats(scales.toArray)),Tensors.tensorOfFloats(input))
  }
  def reference(shape:MoeShape,w:MoeWeights,input:Tensor):Tensor = {
    Codecs.moeReference(shape.width,shape.hidden,shape.experts,shape.topK,w.router,w.packed,w.scales,input)
  }
  def maxError(output:Tensor,expected:Tensor):Float = {
    if (output.numel()!=expected.numel()) throw new IllegalArgumentException(s"output length ${output.numel()}, expected ${expected.numel()}")
    val diff=output.sub(expected)
    try
      val abs=diff.abs()
      try
        val m=Tensors.scalarFloat(abs.max())
        // tolerance check on host copy (fixture oracle boundary)
        val oa=Tensors.toFloatArray(output); val ea=Tensors.toFloatArray(expected)
        var i=0; var maximum=0f
        while i<oa.length do
          val a=oa(i); val want=ea(i)
          if (!java.lang.Float.isFinite(a) || !java.lang.Float.isFinite(want)) throw new IllegalArgumentException(s"output[$i] is nonfinite: got $a, expected $want")
          val err=math.abs(a-want); val tol=2e-4f+1e-3f*math.abs(want)
          if (err>tol) throw new IllegalArgumentException(f"output[$i]: got $a, expected $want, error $err, exceeds $tol")
          maximum=math.max(maximum,err); i+=1
        maximum
      finally abs.close()
    finally diff.close()
  }
}
