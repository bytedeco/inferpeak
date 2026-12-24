package org.bytedeco.inferpeak
import scala.collection.mutable.ArrayBuffer

/** Replica of qwen4/math.rs: ShortConv (newest-first history, speculative
  * window trim) and NGrams/PLE row hashing, plus qwen4.rs constants. */
object Qwen4:
  val batchTokens=8; val batchRows=16
  def sigmoid(x:Float):Float=Codecs.sigmoid(x)
  def shortconvPlanes(w:Array[Float],kernel:Int,channels:Int):Array[Float] =
    if kernel<=0||channels<=0||w.length!=kernel*channels then throw new IllegalArgumentException("invalid ShortConv weights")
    val planes=new Array[Float](w.length); var idx=0; var tap=kernel-1
    while tap>=0 do { var c=0; while c<channels do { planes(idx)=w(c*kernel+tap); idx+=1; c+=1 }; tap-=1 }
    planes

final class ShortConv(val weights:Array[Float],val kernel:Int,val dilation:Int):
  var history:Array[Array[Float]]=Array.empty[Array[Float]]
  var speculative:Long=0L
  def beginWindow(span:Long):Unit={ speculative=span }
  def finishWindow(rejected:Long):Unit=
    val drop=math.min(math.max(0L,rejected),history.length.toLong).toInt
    var nh=history.drop(drop)
    speculative=0L
    val keep=(kernel-1)*dilation
    if nh.length>keep then nh=nh.take(math.max(0,keep))
    history=nh
  def push(xIn:Array[Float]):Array[Float] =
    val x=xIn.clone()
    var h=Array[Array[Float]](x) ++ history
    val channels=x.length; val planes=weights; val out=new Array[Float](channels)
    var p=0; while p<kernel do
      val si=p.toLong*dilation
      if si<h.length then { val sample=h(si.toInt); var c=0; while c<channels do { out(c)+=planes(p*channels+c)*sample(c); c+=1 } }
      p+=1
    var i=0; while i<out.length do { out(i)=out(i)*Codecs.sigmoid(out(i)); i+=1 }
    val cap=(kernel-1).toLong*dilation+speculative
    if h.length>cap then h=h.take(math.max(0L,cap).toInt)
    history=h; out

final class NGrams(val vocab:Int,val eos:Int,val headsPerOrder:Int,val multipliers:Array[Long],val sizes:Array[Long],val offsets:Array[Long]):
  var previous:Array[Int]=Array.fill(multipliers.length-1)(eos)
  def totalRows:Long=sizes.sum
  def rows(token:Int):Array[Int] =
    val n=multipliers.length
    val out=new Array[Int](sizes.length); var hash=token.toLong*multipliers(0); var offset=0L; var ri=0
    var i=0; while i<previous.length do
      hash^=(previous(i).toLong*multipliers(i+1))
      var h=0; while h<headsPerOrder do { val size=sizes(i*headsPerOrder+h); out(ri)=(offset+hash%size).toInt; ri+=1; offset+=size; h+=1 }
      i+=1
    if token==eos then java.util.Arrays.fill(previous,eos)
    else if previous.length>0 then { System.arraycopy(previous,0,previous,1,previous.length-1); previous(0)=token }
    out

object NGrams:
  def create(vocab:Int,eos:Int,hpo:Int,mult:Array[Long],sizes:Array[Long],offsets:Array[Long]):NGrams =
    val n=mult.length
    if eos<0||eos>=vocab||n<2||hpo<=0||(n-1)*hpo!=sizes.length||sizes.length!=offsets.length then throw new IllegalArgumentException("invalid Qwen4 n-gram parameters")
    for m<-mult do if m<=0 then { try math.multiplyExact(m,vocab.toLong) catch case _:ArithmeticException=> throw new IllegalArgumentException("invalid Qwen4 n-gram parameters") }
    var total=0L; var i=0
    while i<sizes.length do
      if sizes(i)<=0||offsets(i)!=total then throw new IllegalArgumentException("invalid Qwen4 n-gram sizes or offsets")
      try total=math.addExact(total,sizes(i)) catch case _:ArithmeticException=> throw new IllegalArgumentException("Qwen4 PLE table overflow")
      i+=1
    new NGrams(vocab,eos,hpo,mult.clone(),sizes.clone(),offsets.clone())
  def rowsFor(token:Int,vocab:Int,eos:Int,hpo:Int,mult:Array[Long],sizes:Array[Long],offsets:Array[Long],previousIn:Array[Int]):(Array[Int],Array[Int]) =
    val g=create(vocab,eos,hpo,mult,sizes,offsets); g.previous=previousIn.clone()
    val rows=g.rows(token); (rows,g.previous)
