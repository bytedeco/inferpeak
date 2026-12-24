package org.bytedeco.inferpeak
import scala.math.{max, min, abs}
import scala.collection.mutable.{ArrayBuffer, HashMap, Queue}
import java.util.Arrays

object Mistral5:
  private def sig(x:Float):Float=(1.0/(1.0+math.exp(-x.toDouble))).toFloat
  private def dotF(a:Array[Float],b:Array[Float]):Float={ var s=0f; var i=0; while i<a.length do { s+=a(i)*b(i); i+=1 }; s }
  private def rmsInPlace(x:Array[Float],w:Array[Float],eps:Float,off:Int,len:Int):Unit =
    var ss=0f; var i=0; while i<len do { ss+=x(off+i)*x(off+i); i+=1 }
    val inv=(1.0/math.sqrt(ss.toDouble/len+eps)).toFloat; i=0; while i<len do { x(off+i)*=inv*w(i); i+=1 }
  def rmsNorm(x:Array[Float],w:Array[Float],eps:Float):Array[Float] =
    if x.isEmpty then throw new IllegalArgumentException("empty rms_norm")
    Codecs.checkFinite(x); Codecs.checkFinite(w); val o=x.clone(); rmsInPlace(o,w,eps,0,x.length); o
  def dot(a:Array[Float],b:Array[Float]):Float={ if a.length!=b.length then throw new IllegalArgumentException("dot length mismatch"); dotF(a,b) }
  def accumulate(dst:Array[Float],src:Array[Float],scale:Float):Array[Float] =
    if dst.length!=src.length then throw new IllegalArgumentException("accumulate length mismatch")
    Codecs.checkFinite(dst); Codecs.checkFinite(src); dst.zip(src).map((d,s)=>d+scale*s)
  def readStreams(streams:Array[Float],dim:Int,logits:Array[Float]):Array[Float] =
    if dim<=0||streams.length%dim!=0||logits.length!=streams.length/dim then throw new IllegalArgumentException("read_streams dimensions")
    Codecs.checkFinite(streams); Codecs.checkFinite(logits); val read=new Array[Float](dim)
    for s <- logits.indices do { val g=sig(logits(s)); var i=0; while i<dim do { read(i)+=g*streams(s*dim+i); i+=1 } }
    read
  def writeStreams(streams:Array[Float],update:Array[Float],wl:Array[Float],rl:Array[Float],mf:Float):Array[Float] =
    if update.isEmpty||streams.length%update.length!=0||wl.length!=streams.length/update.length then throw new IllegalArgumentException("write_streams dimensions")
    Codecs.checkFinite(streams); Codecs.checkFinite(update); Codecs.checkFinite(wl); Codecs.checkFinite(rl)
    val o=streams.clone(); val d=update.length
    for s <- wl.indices do { val keep=1f-mf*sig(-rl(s)); val gain=2f*sig(wl(s)); var i=0; while i<d do { val idx=s*d+i; o(idx)=keep*o(idx)+gain*update(i); i+=1 } }
    o
  def activate(x:Array[Float],clamp:Float):Array[Float] =
    if clamp<=0|| !java.lang.Float.isFinite(clamp) then throw new IllegalArgumentException("invalid clamp")
    Codecs.checkFinite(x); x.map(v=>{ val t=math.tanh(max(0f,v)/clamp).toFloat; (clamp*t)*(clamp*t) })
  final case class RouteItem(id:Int, weight:Float)
  def route(logits:Array[Float],bias:Array[Float],k:Int,scale:Float):Array[RouteItem] =
    if k<=0||k>logits.length||bias.length!=logits.length then throw new IllegalArgumentException("invalid route args")
    Codecs.checkFinite(logits); Codecs.checkFinite(bias)
    val sigArr=logits.map(sig); val idx=logits.indices.toArray.sortBy(i=> -(sigArr(i)+bias(i)))
    var sum=0f; var i=0; while i<k do { sum+=sigArr(idx(i)); i+=1 }; sum=max(sum,1e-20f)
    (0 until k).map(i=>RouteItem(idx(i),sigArr(idx(i))/sum*scale)).toArray
  def convolve(qkv:Array[Float],weights:Array[Float],history:Array[Float]):(Array[Float],Array[Float]) =
    if qkv.isEmpty||weights.isEmpty||weights.length%qkv.length!=0 then throw new IllegalArgumentException("convolve dimensions")
    val kernel=weights.length/qkv.length; val past=kernel-1
    if history.length!=qkv.length*past then throw new IllegalArgumentException("convolve history length")
    Codecs.checkFinite(qkv); Codecs.checkFinite(weights); Codecs.checkFinite(history)
    val q=qkv.clone(); val h=history.clone()
    var i=0; while i<q.length do
      var y=0f; var j=0; while j<past do { y+=h(i*past+j)*weights(i*kernel+j); j+=1 }
      y+=q(i)*weights(i*kernel+past)
      if past>0 then { System.arraycopy(h,i*past+1,h,i*past,past-1); h(i*past+past-1)=q(i) }
      q(i)=y*sig(y); i+=1
    (q,h)
  def decay(logit:Float,dtBias:Float,aLog:Float):Float =
    val dt=logit+dtBias; val sp=max(0f,dt)+math.log1p(math.exp(-abs(dt).toDouble)).toFloat; math.exp(-math.exp(aLog.toDouble)*sp).toFloat
  def gatedNorm(out:Array[Float],gate:Array[Float],w:Array[Float],dim:Int,eps:Float):Array[Float] =
    if dim<=0||out.length!=gate.length||w.length!=out.length||out.length%dim!=0 then throw new IllegalArgumentException("gated_norm dimensions")
    Codecs.checkFinite(out); Codecs.checkFinite(gate); Codecs.checkFinite(w)
    val o=out.clone(); var i=0; while i<o.length do { o(i)*=gate(i)*sig(gate(i)); i+=1 }
    var off=0; while off<o.length do { rmsInPlace(o,w,eps,off,dim); off+=dim }
    o
  def deltaProduct(state:Array[Float],q:Array[Float],keys:Array[Float],values:Array[Float],decayF:Float,betas:Array[Float]):Array[Float] =
    val dk=q.length; if dk<=0||state.length%dk!=0 then throw new IllegalArgumentException("delta_product state dimensions")
    val dv=state.length/dk; val steps=keys.length/dk
    if values.length!=steps*dv||betas.length!=steps then throw new IllegalArgumentException("delta_product value dimensions")
    Codecs.checkFinite(state); Codecs.checkFinite(q); Codecs.checkFinite(keys); Codecs.checkFinite(values); Codecs.checkFinite(betas)
    val st=state.clone(); val kk=keys.clone(); var i=0; while i<st.length do { st(i)*=decayF; i+=1 }
    for s <- 0 until steps do
      val seg=kk.slice(s*dk,(s+1)*dk); val norm=(1.0/math.sqrt(dotF(seg,seg).toDouble+1e-6)).toFloat
      i=0; while i<dk do { kk(s*dk+i)*=norm; i+=1 }
      val beta=sig(betas(s))
      for row <- 0 until dv do
        var d=0f; i=0; while i<dk do { d+=st(row*dk+i)*kk(s*dk+i); i+=1 }
        val delta=beta*(values(s*dv+row)-d); i=0; while i<dk do { st(row*dk+i)+=delta*kk(s*dk+i); i+=1 }
    val scale=(1.0/math.sqrt((dotF(q,q).toDouble+1e-6)*dk)).toFloat
    val o=new Array[Float](dv); for row <- 0 until dv do { var d=0f; var i=0; while i<dk do { d+=st(row*dk+i)*q(i); i+=1 }; o(row)=d*scale }
    o
  def kvAttend(keys0:Array[Float],values0:Array[Float],qkv:Array[Float],dim:Int):Array[Float] =
    if dim<=0||qkv.length<2*dim||(qkv.length-2*dim)%dim!=0 then throw new IllegalArgumentException("kv attend dimensions")
    Codecs.checkFinite(keys0); Codecs.checkFinite(values0); Codecs.checkFinite(qkv)
    val nq=(qkv.length-2*dim)/dim; val ks=Arrays.copyOf(keys0,keys0.length+dim); val vs=Arrays.copyOf(values0,values0.length+dim)
    System.arraycopy(qkv,qkv.length-2*dim,ks,keys0.length,dim); System.arraycopy(qkv,qkv.length-dim,vs,values0.length,dim)
    if ks.length%dim!=0||vs.length!=ks.length then throw new IllegalArgumentException("kv cache dimensions")
    val t=ks.length/dim; val scale=(1.0/math.sqrt(dim.toDouble)).toFloat; val output=new Array[Float](nq*dim)
    for qi <- 0 until nq do
      val scores=new Array[Float](t); var mx=Float.NegativeInfinity
      for tt <- 0 until t do { var d=0f; var i=0; while i<dim do { d+=qkv(qi*dim+i)*ks(tt*dim+i); i+=1 }; scores(tt)=d*scale; mx=max(mx,scores(tt)) }
      var sum=0f; var tt=0; while tt<t do { scores(tt)=math.exp((scores(tt)-mx).toDouble).toFloat; sum+=scores(tt); tt+=1 }
      tt=0; while tt<t do { var i=0; while i<dim do { output(qi*dim+i)+=(scores(tt)/sum)*vs(tt*dim+i); i+=1 }; tt+=1 }
    output
  val batchTokens=16; val prefillOuterMax=4608; val prefillMaxSlots=8192; val prefillMinTokensDefault=32

final case class TopkItem(id:Int, value:Float)

class DepthModel(weightBits:Int):
  var v0=5.3f; var v1=1.08f; var sW=0f; var sJ=0f; var sJ2=0f; var sY=0f; var sJy=0f; var emaToks=2.3f; var emaMs=0f; var lastDraft=0f
  val emaV=new Array[Float](8); val seenV=new Array[Float](8)
  locally {
    val init=if weightBits==4 then 1.05f else if weightBits==8 then 1.25f else 1.75f
    lastDraft=init; emaMs=init+5.3f+1.08f*1.8f
    val w=2f; val jm=2f; val jv=2f; sW=w; sJ=w*jm; sJ2=w*(jm*jm+jv); sY=w*(v0+v1*jm); sJy=v0*sJ+v1*sJ2
  }
  def observeVerify(verified:Int,accepted:Int,ms:Float):Unit =
    if !java.lang.Float.isFinite(ms)||ms<=0.1f||ms>60 then return
    val j=verified.toFloat; val lin=v0+v1*j
    if ms<=max(lin*1.75f,12f) then
      val d=0.92f; sW=sW*d+1; sJ=sJ*d+j; sJ2=sJ2*d+j*j; sY=sY*d+ms; sJy=sJy*d+j*ms
      val det=sW*sJ2-sJ*sJ
      if det>0.25 then { val nv0=(sJ2*sY-sJ*sJy)/det; val nv1=(sW*sJy-sJ*sY)/det; if java.lang.Float.isFinite(nv0)&&java.lang.Float.isFinite(nv1) then { v0=max(0.5f,min(40f,nv0)); v1=max(0.02f,min(5f,nv1)) } }
      if verified<8 then { val prev=seenV(verified); val wn=prev*0.85f+1; emaV(verified)=if prev==0 then ms else (emaV(verified)*prev*0.85f+ms)/wn; seenV(verified)=min(wn,12f) }
      val toks=1+accepted; val round=lastDraft+ms; emaToks=0.88f*emaToks+0.12f*toks; emaMs=0.88f*emaMs+0.12f*round
  def verifyCostMs(j:Int):Float =
    val lin=v0+v1*j; if j>=0&&j<8&&seenV(j)>0 then { val a=seenV(j)/(seenV(j)+1.5f); a*emaV(j)+(1-a)*lin } else lin
  def rateTokPerMs:Float=max(0.02f,min(2.5f,emaToks/max(emaMs,0.5f)))
  def state:Array[Float] = { val o=new Array[Float](26); o(0)=v0; o(1)=v1; o(2)=emaToks; o(3)=emaMs; o(4)=lastDraft; o(5)=sW; o(6)=sJ; o(7)=sJ2; o(8)=sY; o(9)=sJy; System.arraycopy(emaV,0,o,10,8); System.arraycopy(seenV,0,o,18,8); o }
  def chooseDepth(probs:Array[Float],minDrafts:Int,sharp:Float,draftMs:Float):Int =
    for p <- probs do if !java.lang.Float.isFinite(p) then throw new IllegalArgumentException("non-finite")
    if minDrafts<0 then throw new IllegalArgumentException("invalid min_drafts")
    val rate=rateTokPerMs; val minStep=0.25f*v1; var bestJ=min(minDrafts,probs.length); var bestVal=Float.NegativeInfinity; var cum=1f; var expected=1f; var curV=0f
    for j <- 0 to probs.length do
      val base=verifyCostMs(j); curV=if j==0 then base else max(base,curV+minStep)
      if j>0 then { cum*=math.pow(max(1e-6f,min(1f,probs(j-1))).toDouble,sharp.toDouble).toFloat; expected+=cum }
      if j>=minDrafts then { val v=expected-rate*(draftMs+curV); if v>bestVal then {bestVal=v;bestJ=j} }
    bestJ

object Dflash2:
  def cpuTopk(logits:Array[Float],k:Int):Array[TopkItem] =
    if logits.isEmpty then throw new IllegalArgumentException("non-finite DFlash2 logits")
    for v <- logits do if !java.lang.Float.isFinite(v) then throw new IllegalArgumentException("non-finite DFlash2 logits")
    if k<=0 then throw new IllegalArgumentException("non-finite DFlash2 logits")
    val top=ArrayBuffer.empty[TopkItem]
    for id <- logits.indices do
      val v=logits(id)
      if top.size<k||v>top.last.value||(v==top.last.value&&id<top.last.id) then
        var pos=0; while pos<top.size&&(top(pos).value>v||(top(pos).value==v&&top(pos).id<id)) do pos+=1
        if pos<k then { top.insert(pos,TopkItem(id,v)); if top.size>k then top.remove(top.size-1) }
    top.toArray
  def observeVerification(sharp:Float,probs:Array[Float],verified:Int,lastProposed:Int,accepted:Int):Float =
    for p <- probs do if !java.lang.Float.isFinite(p) then throw new IllegalArgumentException("non-finite")
    val m=min(min(max(verified,0),max(lastProposed,0)),min(8,probs.length))
    if m==0 then return sharp
    var cum=1f; var pred=0f; var i=0; while i<m do { cum*=math.pow(max(1e-6f,min(1f,probs(i))).toDouble,sharp.toDouble).toFloat; pred+=cum; i+=1 }
    val err=(pred-accepted)/(m+1f); max(0.5f,min(2.5f,sharp*math.exp(0.35f*err.toDouble).toFloat))

class Slru(val budget:Long):
  private final class E(var bytes:Long,var segment:Int=0,var delivered:Boolean=false)
  private val entries=HashMap.empty[Long,E]; private val q0=Queue.empty[Long]; private val q1=Queue.empty[Long]
  private var hits=0L; private var misses=0L; private var evictions=0L
  private def qb(q:scala.collection.mutable.Queue[Long]):Long=q.map(id=>entries.get(id).map(_.bytes).getOrElse(0L)).sum
  private def unlink(id:Long):Unit=entries.get(id).foreach(e=>(if e.segment==1 then q1 else q0).dequeueAll(_==id))
  private def append(id:Long):Unit=entries.get(id).foreach(e=>(if e.segment==1 then q1 else q0).enqueue(id))
  def insert(id:Long,bytes:Long):Unit =
    if bytes<=0||bytes>budget then { misses+=1; return }
    if entries.contains(id) then return
    misses+=1
    while qb(q0)+qb(q1)+bytes>budget do
      val v=if q0.nonEmpty then Some(q0.dequeue()) else if q1.nonEmpty then Some(q1.dequeue()) else None
      v match { case Some(x) => entries.remove(x); evictions+=1; case None => return () }
    if qb(q0)+qb(q1)+bytes>budget then return
    entries(id)=new E(bytes); append(id)
  def touch(id:Long):Unit =
    val e=entries.getOrElse(id,return)
    if e.delivered&&e.segment==1 then { hits+=1; unlink(id); append(id); return }
    unlink(id); if e.delivered then { hits+=1; e.segment=1 }; e.delivered=true; append(id)
    val target=budget-budget/4
    while qb(q1)>target&&q1.size>1 do { val d=q1.dequeue(); entries.get(d).foreach(x=>{x.segment=0; append(d)}) }
  def touchScan(id:Long):Unit =
    val e=entries.getOrElse(id,return); if e.delivered then hits+=1
    if e.segment==1 then { e.delivered=true; unlink(id); append(id); return }
    val target=budget-budget/4; val bytes=e.bytes; unlink(id); e.delivered=true; if qb(q1)+bytes<=target then e.segment=1; append(id)
  def contains(id:Long):Boolean=entries.contains(id)
  def statsJson:String=s"""{"hits":$hits,"misses":$misses,"evictions":$evictions,"resident_bytes":${qb(q0)+qb(q1)},"probation_bytes":${qb(q0)},"protected_bytes":${qb(q1)},"entries":${entries.size},"max_resident_experts":512}"""
  def close():Unit={ entries.clear(); q0.clear(); q1.clear() }
