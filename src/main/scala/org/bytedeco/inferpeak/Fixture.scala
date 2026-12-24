package org.bytedeco.inferpeak
import scala.collection.mutable.ArrayBuffer

final case class MoeShape(width:Int,hidden:Int,experts:Int,topK:Int)
final case class MoeWeights(router:Array[Float],packed:Array[Byte],scales:Array[Float])

object Fixture {
  private def nextBits(state:Array[Int]):Int = {
    var x=state(0); x^=x<<13; x^=x>>17; x^=x<<5; state(0)=x; x
  }
  private def sample(state:Array[Int]):Float = { ((nextBits(state)>>>21).toFloat*(1f/1024f))-1f }
  def fixture(shape:MoeShape):(MoeWeights,Array[Float]) = {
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
    (MoeWeights(router,packed,scales.toArray),input)
  }
  private def quantizedDot(w:MoeWeights,start:Int,input:Array[Float]):Float = {
    var sum=0f; var col=0
    while (col<input.length) {
      val idx=start+col; val by=w.packed(idx/2)&0xff; val nib=(by>>(4*(idx%2)))&15
      val weight=(nib.toFloat-8f)*w.scales(idx/32); sum+=weight*input(col); col+=1
    }
    sum
  }
  def reference(shape:MoeShape,w:MoeWeights,input:Array[Float]):Array[Float] = {
    val width=shape.width; val hidden=shape.hidden; val matrixLen=width*hidden
    val logits=Array.tabulate(shape.experts){e=>var s=0f; var i=0; while (i<width) { s+=w.router(e*width+i)*input(i); i+=1 }; (e,s)}
    val ranked=logits.sortWith((a,b)=> if (a._2==b._2) a._1<b._1 else a._2>b._2)
    val selected=ranked.take(shape.topK).map(p=>(p._1,p._2)).toArray
    val maxLogit=selected(0)._2
    val exps=selected.map(p=>math.exp((p._2-maxLogit).toDouble).toFloat)
    val denom=exps.sum
    val output=new Array[Float](width)
    var si=0
    while (si<selected.length) {
      val expert=selected(si)._1; val routeWeight=exps(si)/denom
      val gateBase=expert*3*matrixLen; val upBase=gateBase+matrixLen; val downBase=upBase+matrixLen
      val active=Array.tabulate(hidden){h=>val g=quantizedDot(w,gateBase+h*width,input); val u=quantizedDot(w,upBase+h*width,input); (g*Codecs.sigmoid(g))*u}
      var row=0
      while (row<width) { output(row)+=routeWeight*quantizedDot(w,downBase+row*hidden,active); row+=1 }
      si+=1
    }
    output
  }
  def maxError(output:Array[Float],expected:Array[Float]):Float = {
    if (output.length!=expected.length) throw new IllegalArgumentException(s"output length ${output.length}, expected ${expected.length}")
    var maximum=0f; var i=0
    while (i<output.length) {
      val a=output(i); val want=expected(i)
      if (!java.lang.Float.isFinite(a) || !java.lang.Float.isFinite(want)) throw new IllegalArgumentException(s"output[$i] is nonfinite: got $a, expected $want")
      val err=math.abs(a-want); val tol=2e-4f+1e-3f*math.abs(want)
      if (err>tol) throw new IllegalArgumentException(f"output[$i]: got $a, expected $want, error $err, exceeds $tol")
      maximum=math.max(maximum,err); i+=1
    }
    maximum
  }
}
