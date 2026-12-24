package org.bytedeco.inferpeak
import scala.collection.mutable.ArrayBuffer
import org.bytedeco.pytorch.{DoubleOptional, Scalar, Tensor, TensorOptional}
import org.bytedeco.pytorch.global.torch

/** Replica of qwen.rs pure kernels, Tensor-first: RMSNorm(offset), causal
  * depthwise conv1d (fused silu), gated delta-rule step, RoPE rotate,
  * softmax, packed in_proj_qkvz/ba split, hybrid-layer predicate. */
object Qwen:
  def rmsNorm(x:Tensor,w:Tensor,eps:Float,offset:Float):Tensor =
    if x==null||x.numel()==0||x.numel()!=w.numel() then throw new IllegalArgumentException("empty RMSNorm input")
    Codecs.checkFinite(x); Codecs.checkFinite(w)
    val size = x.size(x.dim()-1)
    if offset == 0f then torch.rms_norm(x, Array(size), new TensorOptional(w), new DoubleOptional(eps.toDouble))
    else
      val w1 = w.add(new Scalar(offset.toDouble))
      try torch.rms_norm(x, Array(size), new TensorOptional(w1), new DoubleOptional(eps.toDouble)) finally w1.close()
  def silu(x:Float):Float=x*Codecs.sigmoid(x)
  def siluT(x:Tensor):Tensor = torch.silu(x)
  final case class ConvolveResult(x:Tensor,history:Tensor)
  def convolve(xIn:Tensor,w:Tensor,kernel:Int,historyIn:Tensor):ConvolveResult =
    if xIn==null||xIn.numel()==0 then throw new IllegalArgumentException("empty conv input")
    val channels = xIn.numel().toInt
    if w.numel()!=channels.toLong*kernel then throw new IllegalArgumentException(s"conv1d.weight: expected ${channels.toLong*kernel} elements, got ${w.numel()}")
    val keep = w.numel()-channels
    val hist: Tensor = if historyIn==null||historyIn.numel()==0 then Tensors.zeros(Array(keep), torch.ScalarType.Float, null) else historyIn.clone()
    try
      if hist.numel()!=keep then throw new IllegalArgumentException("invalid convolution state")
      val full = Tensors.cat(Seq(hist, xIn.reshape(-1L)), 0L)
      val wv = w.reshape(channels.toLong, kernel.toLong)
      val fv = full.reshape(-1L, channels.toLong)
      try
        // causal depthwise: out[c] = sum_t full[t*C+c]*w[c*K+t]; full is [K?,C] window of last K rows
        val win = fv.narrow(0L, fv.size(0)-kernel.toLong, kernel.toLong)
        try
          val prod = win.t().mul(wv) // [C,K]
          val s = prod.sum(1L); prod.close()
          val y = torch.silu(s); s.close()
          val nh0 = fv.narrow(0L, 1L, keep/channels)
          val nh = nh0.reshape(-1L); nh0.close()
          // caller owns y and nh; full/hist handled below without closing nh source prematurely:
          fv.close(); wv.close(); full.close(); hist.close()
          ConvolveResult(y, nh)
        finally win.close()
      catch { case e:Throwable => fv.close(); wv.close(); full.close(); hist.close(); throw e }
    catch { case e:Throwable => if hist!=null then try hist.close() catch case _:Throwable=>(); throw e }
  final case class DeltaStepResult(memory:Tensor,out:Tensor)
  def deltaStep(memoryIn:Tensor,q:Tensor,k:Tensor,vIn:Tensor,decay:Float,beta:Float):DeltaStepResult =
    if q==null||k==null||q.numel()!=k.numel()||q.numel()==0||memoryIn.numel()!=q.numel()*vIn.numel() then throw new IllegalArgumentException("invalid delta step dimensions")
    val dk=q.numel(); val dv=vIn.numel()
    val mem=memoryIn.reshape(dv, dk).clone()
    // per-row delta rule fused as tensor ops (inferrax GatedDeltaNet essence)
    val dot = mem.mv(k)                    // [dv]
    val corr0 = vIn.sub(dot.mul(new Scalar(decay.toDouble))); dot.close()
    val corr = corr0.mul(new Scalar(beta.toDouble)); corr0.close()
    val outer = torch.outer(k, corr)       // [dk,dv]
    val decayed = mem.mul(new Scalar(decay.toDouble))
    val upd = outer.t()
    val nm = decayed.add(upd); decayed.close(); upd.close(); outer.close(); corr.close(); mem.close()
    val out = nm.mv(q)
    try DeltaStepResult(nm.reshape(-1L), out) catch { case e:Throwable => nm.close(); out.close(); throw e }
    finally ()
  // NOTE: DeltaStepResult.memory reshape view keeps nm alive via view semantics; caller closes result.memory/out files.
  def rotate(xIn:Tensor,rotary:Int,theta:Int,pos:Int):Tensor =
    val x=xIn.clone(); val half=rotary/2
    if half<=0 then return x
    val xv = x.reshape(-1L, rotary.toLong)
    // build cos/sin [half] on x device via host scalars (boundary)
    val cosArr=new Array[Float](half); val sinArr=new Array[Float](half); var i=0
    while i<half do { val a=pos.toDouble*math.pow(theta.toDouble,-i.toDouble/half); cosArr(i)=math.cos(a).toFloat; sinArr(i)=math.sin(a).toFloat; i+=1 }
    val cosT=Tensors.tensorOfFloats(cosArr); val sinT=Tensors.tensorOfFloats(sinArr)
    try
      val aPart=xv.narrow(1L,0L,half.toLong); val bPart=xv.narrow(1L,half.toLong,half.toLong)
      val ac=aPart.mul(cosT); val bs=bPart.mul(sinT); val bc=bPart.mul(cosT); val as=aPart.mul(sinT)
      val na=ac.sub(bs); val nb=bc.add(as)
      ac.close(); bs.close(); bc.close(); as.close(); aPart.close(); bPart.close()
      val cat=Tensors.cat(Seq(na,nb),1L); na.close(); nb.close()
      // remainder dims beyond rotary unchanged
      if xv.size(1)>rotary.toLong then
        val rest=xv.narrow(1L,rotary.toLong,xv.size(1)-rotary.toLong)
        val r=Tensors.cat(Seq(cat,rest),1L); rest.close(); cat.close(); xv.close(); cosT.close(); sinT.close(); x.close(); r
      else { xv.close(); cosT.close(); sinT.close(); x.close(); cat }
    catch { case e:Throwable => xv.close(); cosT.close(); sinT.close(); x.close(); throw e }
  def softmaxVec(x:Tensor):Tensor =
    if x==null||x.numel()==0 then throw new IllegalArgumentException("empty softmax")
    Codecs.checkFinite(x); torch.softmax(x.reshape(-1L), 0L)
  final case class SplitResult(qkv:Tensor,z:Tensor,b:Tensor,a:Tensor)
  def splitNext(packed:Tensor,ba:Tensor,nkL:Long,nvL:Long,dkL:Long,dvL:Long):SplitResult =
    val nk=nkL.toInt; val nv=nvL.toInt; val dk=dkL.toInt; val dv=dvL.toInt
    if nk==0||nv%nk!=0 then throw new IllegalArgumentException("linear value head count must be a multiple of key head count")
    if packed.numel()!=2L*(nk*dk+nv*dv) then throw new IllegalArgumentException("in_proj_qkvz size")
    if ba.numel()!=2L*nv then throw new IllegalArgumentException("in_proj_ba size")
    val group=nv/nk; val vg=group*dv
    val p=packed.reshape(-1L); val bFlat=ba.reshape(-1L)
    val qParts=scala.collection.mutable.ArrayBuffer.empty[Tensor]; val zParts=scala.collection.mutable.ArrayBuffer.empty[Tensor]
    var i=0
    while i<nk do
      val base=i*2*(dk+vg)
      qParts+=p.narrow(0L,base.toLong,dk.toLong)
      qParts+=p.narrow(0L,(base+dk).toLong,dk.toLong)
      qParts+=p.narrow(0L,(base+2*dk).toLong,vg.toLong)
      zParts+=p.narrow(0L,(base+2*dk+vg).toLong,vg.toLong)
      i+=1
    // Interleaved qkv layout is NOT a plain concat of the pieces above in
    // original order: original writes k-block at (nk+i)*dk and v-block at
    // 2*nk*dk+i*vg. Rebuild into zero tensors via copy_ to stay exact.
    val qkv=Tensors.zeros(Array((2*nk*dk+nv*dv).toLong), torch.ScalarType.Float, null)
    val z=Tensors.zeros(Array((nv*dv).toLong), torch.ScalarType.Float, null)
    i=0
    while i<nk do
      val base=i*2*(dk+vg); val kk=(nk+i)*dk; val vv=2*nk*dk+i*vg
      val s1=p.narrow(0L,base.toLong,dk.toLong); val d1=qkv.narrow(0L,(i*dk).toLong,dk.toLong); d1.copy_(s1); s1.close(); d1.close()
      val s2=p.narrow(0L,(base+dk).toLong,dk.toLong); val d2=qkv.narrow(0L,kk.toLong,dk.toLong); d2.copy_(s2); s2.close(); d2.close()
      val s3=p.narrow(0L,(base+2*dk).toLong,vg.toLong); val d3=qkv.narrow(0L,vv.toLong,vg.toLong); d3.copy_(s3); s3.close(); d3.close()
      val s4=p.narrow(0L,(base+2*dk+vg).toLong,vg.toLong); val d4=z.narrow(0L,(i*vg).toLong,vg.toLong); d4.copy_(s4); s4.close(); d4.close()
      i+=1
    qParts.foreach(_.close()); zParts.foreach(_.close())
    val b=Tensors.zeros(Array(nv.toLong), torch.ScalarType.Float, null)
    val a=Tensors.zeros(Array(nv.toLong), torch.ScalarType.Float, null)
    var h=0
    while h<nk do
      val base=h*2*group
      val sb=bFlat.narrow(0L,base.toLong,group.toLong); val db=b.narrow(0L,(h*group).toLong,group.toLong); db.copy_(sb); sb.close(); db.close()
      val sa=bFlat.narrow(0L,(base+group).toLong,group.toLong); val da=a.narrow(0L,(h*group).toLong,group.toLong); da.copy_(sa); sa.close(); da.close()
      h+=1
    p.close(); bFlat.close()
    SplitResult(qkv,z,b,a)
  def isLinear(hasTypes:Boolean,typ:String,index:Int,interval:Long):Boolean =
    if hasTypes then
      if typ==null then throw new IllegalArgumentException(s"invalid attention type for layer $index")
      typ match
        case "linear_attention" => true
        case "full_attention"|"indexed_attention" => false
        case _ => throw new IllegalArgumentException(s"invalid attention type for layer $index")
    else { val iv=if interval==0 then 4L else interval; index%iv!=iv-1 }
  def residentSpan(bytes:Long,perToken:Long):Long =
    if perToken<=0 then throw new IllegalArgumentException("invalid resident per-token bytes")
    val room=(32L<<20)-bytes; if room<=0 then 0L else math.max(0L,math.min(8L,room/perToken))
  def residentLinearEligible(modelType:String,indexerBudget:Long,nv:Long,dk:Long,dv:Long,kernel:Long,hasQkvz:Boolean):Boolean =
    modelType=="qwen4_moe_text"&&indexerBudget>=0&&indexerBudget<=2048&&nv<=64&&dk<=256&&dv<=256&&kernel<=8&& !hasQkvz
  def validateDeltaDims(nk:Long,nv:Long,dk:Long,dv:Long):Unit =
    if nk==0||nv%nk!=0 then throw new IllegalArgumentException("linear value head count must be a multiple of key head count")
    try { math.multiplyExact(nk,dk); math.multiplyExact(nv,dv); math.multiplyExact(2L,(nk*dk+nv*dv)) } catch case _:ArithmeticException=> throw new IllegalArgumentException("tensor dimensions overflow")
  final case class RouteAssignment(id:Int,row:Int,rank:Int,weight:Float)
  final case class NextRoutesResult(routes:Array[RouteAssignment],cursors:Array[Int])
  def nextRoutes(ids:Array[Int],weights:Tensor,rowLens:Array[Int],cursorsIn:Array[Int]):NextRoutesResult =
    val cursors=cursorsIn.clone(); val nrows=rowLens.length
    val wArr=Tensors.toFloatArray(weights)
    val tops=ArrayBuffer.empty[Array[Int]]; val topsW=ArrayBuffer.empty[Array[Float]]
    var off=0; var r=0; while r<nrows do { val len=rowLens(r); tops+=ids.slice(off,off+len); topsW+=wArr.slice(off,off+len); off+=len; r+=1 }
    val sel=ArrayBuffer.empty[Int]
    var done=false; r=0
    while r<nrows&& !done do
      var idx=cursors(r)
      while idx<tops(r).length&& !done do
        if !sel.contains(tops(r)(idx)) then { if sel.size==16 then done=true else sel+=tops(r)(idx) }
        idx+=1
      r+=1
    val out=ArrayBuffer.empty[RouteAssignment]
    r=0; while r<nrows do
      while cursors(r)<tops(r).length&&sel.contains(tops(r)(cursors(r))) do { out+=RouteAssignment(tops(r)(cursors(r)),r,cursors(r),topsW(r)(cursors(r))); cursors(r)+=1 }
      r+=1
    NextRoutesResult(out.toArray,cursors)
  def completeTriples(planes:Array[Int]):Int =
    var complete=0; var t=0
    while t+2<planes.length do
      if planes(t)!=0&&planes(t+1)!=0&&planes(t+2)!=0 then complete+=1 else { planes(t)=0; planes(t+1)=0; planes(t+2)=0 }
      t+=3
    complete
  def mlpRouteTopk(logits:Tensor,k:Int):Array[Int]=Codecs.routeTopkIds(logits,k)
  def blockScratchBytes(hidden:Int,intermediate:Int,experts:Int):Long =
    try math.multiplyExact(hidden.toLong,intermediate)*4+experts.toLong*16 catch case _:ArithmeticException=> throw new IllegalArgumentException("tensor dimensions overflow")
