package org.bytedeco.inferpeak
import scala.collection.mutable.ArrayBuffer
import org.bytedeco.pytorch.{Scalar, Tensor}
import org.bytedeco.pytorch.global.torch

/** Replica of qwen4/math.rs: ShortConv (newest-first history, speculative
  * window trim) and NGrams/PLE row hashing, Tensor-first for compute data;
  * token ids / hash params remain host index boundary values. */
object Qwen4:
  val batchTokens=8; val batchRows=16
  def sigmoid(x:Float):Float=Codecs.sigmoid(x)
  def shortconvPlanes(w:Tensor,kernel:Int,channels:Int):Tensor =
    if kernel<=0||channels<=0||w.numel()!=kernel.toLong*channels then throw new IllegalArgumentException("invalid ShortConv weights")
    val wv=w.reshape(channels.toLong,kernel.toLong)
    val f=wv.flip(1L); wv.close()
    val r=f.reshape(-1L); f.close(); r

final class ShortConv(val weights:Tensor,val kernel:Int,val dilation:Int):
  var history:Tensor = Tensors.zeros(Array(0L), torch.ScalarType.Float, null)
  var speculative:Long=0L
  private def channelsOf(t:Tensor):Int = if t==null||t.numel()==0 then 0 else weights.numel().toInt/kernel
  def beginWindow(span:Long):Unit={ speculative=span }
  def finishWindow(rejected:Long):Unit=
    if history==null||history.numel()==0 then { speculative=0L; return }
    val ch=channelsOf(history); val rows=history.numel()/ch
    val drop=math.min(math.max(0L,rejected),rows)
    val keepRows=math.max(0L, math.min(rows-drop, ((kernel-1)*dilation).toLong))
    val hv=history.reshape(-1L,ch.toLong)
    val kept=hv.narrow(0L,drop,keepRows)
    val nh=kept.reshape(-1L); kept.close(); hv.close()
    history.close(); history=nh; speculative=0L
  def push(xIn:Tensor):Tensor =
    val x=xIn.clone(); val channels=x.numel().toInt
    val hist2 = if history==null||history.numel()==0 then x.reshape(1L,channels.toLong).clone() else Tensors.cat(Seq(x.reshape(1L,channels.toLong),history.reshape(-1L,channels.toLong)),0L)
    x.close()
    val planes=weights.reshape(kernel.toLong,channels.toLong)
    val idxBuf=scala.collection.mutable.ArrayBuffer.empty[Long]
    var p=0; while p<kernel do { val si=p.toLong*dilation; if si<hist2.size(0) then idxBuf+=si; p+=1 }
    val idx=Tensors.tensorOfLongs(idxBuf.toArray)
    val sel=hist2.index_select(0L,idx); idx.close()
    val pl=planes.narrow(0L,0L,idxBuf.size.toLong)
    val prod=pl.mul(sel); pl.close(); sel.close()
    val sum=prod.sum(0L); prod.close()
    val out=torch.silu(sum); sum.close(); planes.close()
    val cap=((kernel-1).toLong*dilation+speculative)
    val nh = if cap<=0 then Tensors.zeros(Array(0L),torch.ScalarType.Float,null)
      else { val kept=hist2.narrow(0L,0L,math.min(cap,hist2.size(0))); val r=kept.reshape(-1L); kept.close(); r }
    hist2.close(); history.close(); history=nh
    out
  def close():Unit={ weights.close(); if history!=null then history.close() }

final class NGrams(val vocab:Int,val eos:Int,val headsPerOrder:Int,val multipliers:Array[Long],val sizes:Array[Long],val offsets:Array[Long]):
  var previous:Tensor = Tensors.tensorOfLongs(Array.fill(math.max(0,multipliers.length-1))(eos.toLong))
  def totalRows:Long=sizes.sum
  def rows(token:Int):Tensor =
    val prev=Tensors.toLongArray(previous)
    val n=multipliers.length
    val out=new Array[Long](sizes.length); var hash=token.toLong*multipliers(0); var offset=0L; var ri=0
    var i=0; while i<prev.length do
      hash^=(prev(i)*multipliers(i+1))
      var h=0; while h<headsPerOrder do { val size=sizes(i*headsPerOrder+h); out(ri)=(offset+hash%size); ri+=1; offset+=size; h+=1 }
      i+=1
    if token==eos then
      previous.close(); previous=Tensors.tensorOfLongs(Array.fill(math.max(0,n-1))(eos.toLong))
    else if prev.length>0 then
      val np=new Array[Long](prev.length); np(0)=token.toLong; System.arraycopy(prev,0,np,1,prev.length-1)
      previous.close(); previous=Tensors.tensorOfLongs(np)
    Tensors.tensorOfLongs(out)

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
  def create(vocab:Int,eos:Int,hpo:Int,mult:Tensor,sizes:Tensor,offsets:Tensor):NGrams =
    create(vocab,eos,hpo,Tensors.toLongArray(mult),Tensors.toLongArray(sizes),Tensors.toLongArray(offsets))
  def rowsFor(token:Int,vocab:Int,eos:Int,hpo:Int,mult:Array[Long],sizes:Array[Long],offsets:Array[Long],previousIn:Tensor):(Tensor,Tensor) =
    val g=create(vocab,eos,hpo,mult,sizes,offsets); g.previous.close(); g.previous=if previousIn==null then g.previous else previousIn.clone()
    val rows=g.rows(token); (rows,g.previous.clone())
