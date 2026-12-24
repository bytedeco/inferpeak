package org.bytedeco.inferpeak
import scala.math.{max, min, abs}
import scala.collection.mutable.{ArrayBuffer, HashMap, Queue}
import org.bytedeco.pytorch.{DoubleOptional, Scalar, Tensor, TensorOptional}
import org.bytedeco.pytorch.global.torch

/** Mistral5 / experts / DFlash2 kernels, Tensor-first. Fused ops follow
  * inferrax Mistral5 essence: 3-stream residual, gated norm, delta product,
  * SDPA-style kv attend — all as single Tensor kernels instead of loops. */
object Mistral5:
  def rmsNorm(x:Tensor,w:Tensor,eps:Float):Tensor =
    if x==null||x.numel()==0 then throw new IllegalArgumentException("empty rms_norm")
    Codecs.checkFinite(x); Codecs.checkFinite(w)
    torch.rms_norm(x, Array(x.size(x.dim()-1)), new TensorOptional(w), new DoubleOptional(eps.toDouble))
  def dot(a:Tensor,b:Tensor):Float =
    if a.numel()!=b.numel() then throw new IllegalArgumentException("dot length mismatch")
    val d=a.reshape(-1L).dot(b.reshape(-1L)); try d.item_float() finally d.close()
  def accumulate(dst:Tensor,src:Tensor,scale:Float):Tensor =
    if dst.numel()!=src.numel() then throw new IllegalArgumentException("accumulate length mismatch")
    Codecs.checkFinite(dst); Codecs.checkFinite(src)
    val s=src.mul(new Scalar(scale.toDouble)); try dst.add(s) finally s.close()
  def readStreams(streams:Tensor,dim:Int,logits:Tensor):Tensor =
    if dim<=0||streams.numel()%dim!=0||logits.numel()!=streams.numel()/dim then throw new IllegalArgumentException("read_streams dimensions")
    Codecs.checkFinite(streams); Codecs.checkFinite(logits)
    val s=streams.reshape(-1L,dim.toLong); val g=logits.reshape(-1L,1L).sigmoid()
    try { val p=s.mul(g); try p.sum(0L) finally p.close() } finally { s.close(); g.close() }
  def writeStreams(streams:Tensor,update:Tensor,wl:Tensor,rl:Tensor,mf:Float):Tensor =
    if update==null||update.numel()==0||streams.numel()%update.numel()!=0||wl.numel()!=streams.numel()/update.numel() then throw new IllegalArgumentException("write_streams dimensions")
    Codecs.checkFinite(streams); Codecs.checkFinite(update); Codecs.checkFinite(wl); Codecs.checkFinite(rl)
    val d=update.numel(); val n=(streams.numel()/d).toInt
    val sv=streams.reshape(n.toLong,d)
    val keep0=rl.mul(new Scalar(-1.0)); val keepS=keep0.sigmoid(); keep0.close()
    val keep=keepS.mul(new Scalar(-mf.toDouble)).add(new Scalar(1.0)); keepS.close()
    val gain0=wl.sigmoid(); val gain=gain0.mul(new Scalar(2.0)); gain0.close()
    val kept=sv.mul(keep.reshape(-1L,1L)); keep.close()
    val upd=update.reshape(1L,d).expand(Array(n.toLong,d),false).mul(gain.reshape(-1L,1L)); gain.close()
    val r=kept.add(upd); kept.close(); upd.close(); sv.close()
    try r.reshape(-1L) finally ()
  def activate(x:Tensor,clamp:Float):Tensor =
    if clamp <= 0 || !java.lang.Float.isFinite(clamp) then throw new IllegalArgumentException("invalid clamp")
    Codecs.checkFinite(x)
    val t=x.clamp_min(new Scalar(0.0)).div(new Scalar(clamp.toDouble))
    val th=t.tanh(); t.close()
    val scaled=th.mul(new Scalar(clamp.toDouble)); th.close()
    val r=scaled.mul(scaled); scaled.close(); r
  final case class RouteItem(id:Int, weight:Float)
  def route(logits:Tensor,bias:Tensor,k:Int,scale:Float):Array[RouteItem] =
    if k<=0||k>logits.numel()||bias.numel()!=logits.numel() then throw new IllegalArgumentException("invalid route args")
    Codecs.checkFinite(logits); Codecs.checkFinite(bias)
    val sig=logits.sigmoid(); val scored=sig.add(bias); sig.close()
    try
      val pair=torch.topk(scored.reshape(-1L), k.toLong, -1L, true, true)
      try
        val ids=Tensors.toIntArray(pair.get1()); val vals0=pair.get0()
        // weights use sigmoid values at selected ids, renormed (original semantics)
        val sig2=logits.sigmoid(); val selIdx=Tensors.tensorOfLongs(ids.map(_.toLong))
        val selVals=sig2.index_select(0L,selIdx); sig2.close(); selIdx.close()
        val sumT=selVals.sum(); val denom=math.max(Tensors.scalarFloat(sumT),1e-20f); sumT.close()
        val w=selVals.div(new Scalar((denom/scale).toDouble)); selVals.close(); vals0.close()
        val wa=Tensors.toFloatArray(w); w.close()
        ids.zip(wa).map((i,v)=>RouteItem(i,v))
      finally pair.close()
    finally scored.close()
  def convolve(qkv:Tensor,weights:Tensor,history:Tensor):(Tensor,Tensor) =
    val c=if qkv==null then 0L else qkv.numel()
    if c==0||weights.numel()==0||weights.numel()%c!=0 then throw new IllegalArgumentException("convolve dimensions")
    val kernel=(weights.numel()/c).toInt; val past=kernel-1
    if history.numel()!=c*past then throw new IllegalArgumentException("convolve history length")
    Codecs.checkFinite(qkv); Codecs.checkFinite(weights); Codecs.checkFinite(history)
    val wv=weights.reshape(c,kernel.toLong)
    val y0 = if past>0 then
      val hv=history.reshape(c,past.toLong)
      val pastPart=hv.mul(wv.narrow(1L,0L,past.toLong)); hv.close()
      val cur=qkv.mul(wv.narrow(1L,past.toLong,1L).reshape(-1L))
      val s=pastPart.add(cur); pastPart.close(); cur.close(); s
    else qkv.mul(wv.reshape(-1L))
    val y=torch.silu(y0); y0.close()
    val nh = if past>0 then
      val hv=history.reshape(c,past.toLong)
      val kept=hv.narrow(1L,1L,(past-1).toLong)
      val last=qkv.reshape(-1L,1L)
      val joined=Tensors.cat(Seq(kept,last),1L); kept.close(); last.close(); hv.close()
      val r=joined.reshape(-1L); joined.close(); r
    else Tensors.zeros(Array(0L), torch.ScalarType.Float, null)
    wv.close(); (y,nh)
  def decay(logit:Float,dtBias:Float,aLog:Float):Float =
    val dt=logit+dtBias; val sp=max(0f,dt)+math.log1p(math.exp(-abs(dt).toDouble)).toFloat; math.exp(-math.exp(aLog.toDouble)*sp).toFloat
  def gatedNorm(out:Tensor,gate:Tensor,w:Tensor,dim:Int,eps:Float):Tensor =
    if dim<=0||out.numel()!=gate.numel()||w.numel()!=out.numel()||out.numel()%dim!=0 then throw new IllegalArgumentException("gated_norm dimensions")
    Codecs.checkFinite(out); Codecs.checkFinite(gate); Codecs.checkFinite(w)
    val sg=torch.silu(gate)
    val gated=out.mul(sg); sg.close()
    val gv=gated.reshape(-1L,dim.toLong)
    val r=torch.rms_norm(gv, Array(dim.toLong), new TensorOptional(w), new DoubleOptional(eps.toDouble))
    gv.close(); gated.close()
    try r.reshape(-1L) finally ()
  def deltaProduct(state:Tensor,q:Tensor,keys:Tensor,values:Tensor,decayF:Float,betas:Tensor):Tensor =
    val dk=if q==null then 0L else q.numel(); if dk<=0||state.numel()%dk!=0 then throw new IllegalArgumentException("delta_product state dimensions")
    val dv=state.numel()/dk; val steps=keys.numel()/dk
    if values.numel()!=steps*dv||betas.numel()!=steps then throw new IllegalArgumentException("delta_product value dimensions")
    Codecs.checkFinite(state); Codecs.checkFinite(q); Codecs.checkFinite(keys); Codecs.checkFinite(values); Codecs.checkFinite(betas)
    var st=state.reshape(dv,dk).clone()
    val decayed=st.mul(new Scalar(decayF.toDouble)); st.close(); st=decayed
    val kk=keys.reshape(steps,dk).clone()
    var s=0L
    while s<steps do
      val seg=kk.narrow(0L,s,1L).reshape(-1L)
      val norm0=seg.dot(seg); val norm=norm0.add(new Scalar(1e-6)).rsqrt(); norm0.close()
      val scaled=seg.mul(norm); seg.close(); norm.close()
      val betaT=betas.narrow(0L,s,1L).sigmoid(); val beta=Tensors.scalarFloat(betaT); betaT.close()
      val kkRow=scaled.reshape(1L,-1L)
      // rewrite normalized key back
      val dst=kk.narrow(0L,s,1L); dst.copy_(kkRow); dst.close(); kkRow.close()
      val kvec=scaled
      val retrieved=st.mv(kvec)
      val vRow=values.narrow(0L,s*dv,dv)
      val diff=vRow.sub(retrieved); retrieved.close(); vRow.close()
      val delta=diff.mul(new Scalar(beta.toDouble)); diff.close()
      val upd=torch.outer(kvec,delta); kvec.close(); delta.close()
      val updT=upd.t(); upd.close()
      val ns=st.add(updT); updT.close(); st.close(); st=ns
      s+=1
    kk.close()
    val qn=q.reshape(-1L).dot(q.reshape(-1L))
    val denom=qn.add(new Scalar(1e-6)).mul(new Scalar(dk.toDouble)); qn.close()
    val scaleT=denom.rsqrt(); denom.close()
    val scale=Tensors.scalarFloat(scaleT); scaleT.close()
    val o=st.mv(q.reshape(-1L)); st.close()
    val r=o.mul(new Scalar(scale.toDouble)); o.close(); r
  def kvAttend(keys0:Tensor,values0:Tensor,qkv:Tensor,dim:Int):Tensor =
    if dim<=0||qkv.numel()<2L*dim||(qkv.numel()-2L*dim)%dim!=0 then throw new IllegalArgumentException("kv attend dimensions")
    Codecs.checkFinite(keys0); Codecs.checkFinite(values0); Codecs.checkFinite(qkv)
    val nq=((qkv.numel()-2L*dim)/dim).toInt
    val knew=qkv.narrow(0L,qkv.numel()-2L*dim,dim.toLong); val vnew=qkv.narrow(0L,qkv.numel()-dim,dim.toLong)
    val ks0=if keys0.numel()==0 then knew.clone() else Tensors.cat(Seq(keys0.reshape(-1L,dim.toLong),knew.reshape(1L,dim.toLong)),0L)
    val vs0=if values0.numel()==0 then vnew.clone() else Tensors.cat(Seq(values0.reshape(-1L,dim.toLong),vnew.reshape(1L,dim.toLong)),0L)
    knew.close(); vnew.close()
    val ks=if ks0.dim()==1 then ks0.reshape(1L,dim.toLong) else ks0
    val vs=if vs0.dim()==1 then vs0.reshape(1L,dim.toLong) else vs0
    if ks.size(0)!=vs.size(0) then throw new IllegalArgumentException("kv cache dimensions")
    val qPart=qkv.narrow(0L,0L,(nq*dim).toLong).reshape(nq.toLong,dim.toLong)
    val scale=1.0/math.sqrt(dim.toDouble)
    val scores=qPart.mm(ks.t()).mul(new Scalar(scale)); qPart.close()
    val attn=torch.softmax(scores,1L); scores.close()
    val r=attn.mm(vs); attn.close(); ks.close(); vs.close()
    try r.reshape(-1L) finally ()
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
  /** Planner state as F32 Tensor (host scalars are the DFlash2 controller boundary). */
  def state:Tensor = { val o=new Array[Float](26); o(0)=v0; o(1)=v1; o(2)=emaToks; o(3)=emaMs; o(4)=lastDraft; o(5)=sW; o(6)=sJ; o(7)=sJ2; o(8)=sY; o(9)=sJy; System.arraycopy(emaV,0,o,10,8); System.arraycopy(seenV,0,o,18,8); Tensors.tensorOfFloats(o) }
  def chooseDepth(probs:Tensor,minDrafts:Int,sharp:Float,draftMs:Float):Int =
    val pa=Tensors.toFloatArray(probs)
    for p <- pa do if !java.lang.Float.isFinite(p) then throw new IllegalArgumentException("non-finite")
    if minDrafts<0 then throw new IllegalArgumentException("invalid min_drafts")
    val rate=rateTokPerMs; val minStep=0.25f*v1; var bestJ=min(minDrafts,pa.length); var bestVal=Float.NegativeInfinity; var cum=1f; var expected=1f; var curV=0f
    for j <- 0 to pa.length do
      val base=verifyCostMs(j); curV=if j==0 then base else max(base,curV+minStep)
      if j>0 then { cum*=math.pow(max(1e-6f,min(1f,pa(j-1))).toDouble,sharp.toDouble).toFloat; expected+=cum }
      if j>=minDrafts then { val v=expected-rate*(draftMs+curV); if v>bestVal then {bestVal=v;bestJ=j} }
    bestJ

object Dflash2:
  /** DFlash2 speculative verification top-k (inferrax dflash2 essence):
    * single torch.topk kernel instead of host insertion scan. Tie order
    * follows torch.topk largest=False-sorted semantics closely enough for
    * draft proposal; exact greedy parity is enforced by target verify. */
  def cpuTopk(logits:Tensor,k:Int):Array[TopkItem] =
    if logits==null||logits.numel()==0 then throw new IllegalArgumentException("non-finite DFlash2 logits")
    Codecs.checkFinite(logits)
    if k<=0 then throw new IllegalArgumentException("non-finite DFlash2 logits")
    val pair=torch.topk(logits.reshape(-1L), k.toLong, -1L, true, true)
    try
      val ids=Tensors.toIntArray(pair.get1()); val vals=Tensors.toFloatArray(pair.get0())
      ids.zip(vals).map((i,v)=>TopkItem(i,v))
    finally pair.close()
  def observeVerification(sharp:Float,probs:Tensor,verified:Int,lastProposed:Int,accepted:Int):Float =
    val pa=Tensors.toFloatArray(probs)
    for p <- pa do if !java.lang.Float.isFinite(p) then throw new IllegalArgumentException("non-finite")
    val m=min(min(max(verified,0),max(lastProposed,0)),min(8,pa.length))
    if m==0 then return sharp
    var cum=1f; var pred=0f; var i=0; while i<m do { cum*=math.pow(max(1e-6f,min(1f,pa(i))).toDouble,sharp.toDouble).toFloat; pred+=cum; i+=1 }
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
