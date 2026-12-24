package org.bytedeco.inferpeak
import scala.collection.mutable.ArrayBuffer

/** Replica of qwen.rs pure kernels: RMSNorm(offset), causal depthwise
  * conv1d, gated delta-rule step, RoPE rotate, softmax, packed
  * in_proj_qkvz/ba split, hybrid-layer predicate and resident sizing. */
object Qwen:
  def rmsNorm(x:Array[Float],w:Array[Float],eps:Float,offset:Float):Array[Float] =
    if x.isEmpty||x.length!=w.length then throw new IllegalArgumentException("empty RMSNorm input")
    var dot=0f; for v<-x do dot+=v*v
    val inv=(1.0/math.sqrt(dot.toDouble/x.length+eps)).toFloat
    x.zip(w).map{case (a,b)=> if !java.lang.Float.isFinite(a)|| !java.lang.Float.isFinite(b) then throw new IllegalArgumentException("non-finite"); a*inv*(b+offset)}
  def silu(x:Float):Float=x*Codecs.sigmoid(x)
  final case class ConvolveResult(x:Array[Float],history:Array[Float])
  def convolve(xIn:Array[Float],w:Array[Float],kernel:Int,historyIn:Array[Float]):ConvolveResult =
    val x=xIn.clone(); var hist=historyIn.clone(); val channels=x.length
    if w.length!=channels*kernel then throw new IllegalArgumentException(s"conv1d.weight: expected ${channels.toLong*kernel} elements, got ${w.length}")
    val keep=w.length-channels
    if hist.isEmpty then hist=new Array[Float](keep)
    if hist.length!=keep then throw new IllegalArgumentException("invalid convolution state")
    val full=new Array[Float](hist.length+channels); System.arraycopy(hist,0,full,0,hist.length); System.arraycopy(xIn,0,full,hist.length,channels)
    var i=0; while i<channels do { var sum=0f; var t=0; while t<kernel do { sum+=full(t*channels+i)*w(i*kernel+t); t+=1 }; x(i)=silu(sum); i+=1 }
    val nh=new Array[Float](keep); System.arraycopy(full,channels,nh,0,keep)
    ConvolveResult(x,nh)
  final case class DeltaStepResult(memory:Array[Float],out:Array[Float])
  def deltaStep(memoryIn:Array[Float],q:Array[Float],k:Array[Float],vIn:Array[Float],decay:Float,beta:Float):DeltaStepResult =
    val mem=memoryIn.clone(); val v=vIn.clone()
    if q.length!=k.length||q.isEmpty||mem.length!=q.length*v.length then throw new IllegalArgumentException("invalid delta step dimensions")
    var i=0; while i<v.length do
      val off=i*k.length
      var dot=0f; var j=0; while j<k.length do { dot+=mem(off+j)*k(j); j+=1 }
      val correction=(v(i)-decay*dot)*beta
      j=0; while j<k.length do { mem(off+j)=decay*mem(off+j)+k(j)*correction; j+=1 }
      var o=0f; j=0; while j<q.length do { o+=mem(off+j)*q(j); j+=1 }; v(i)=o; i+=1
    DeltaStepResult(mem,v)
  def rotate(xIn:Array[Float],rotary:Int,theta:Int,pos:Int):Array[Float] =
    val x=xIn.clone(); val half=rotary/2; var i=0
    while i<half do
      val angle=pos.toDouble*math.pow(theta.toDouble,-i.toDouble/half)
      val s=math.sin(angle).toFloat; val c=math.cos(angle).toFloat
      val a=x(i); val b=x(half+i); x(i)=a*c-b*s; x(half+i)=b*c+a*s; i+=1
    x
  def softmaxVec(xIn:Array[Float]):Array[Float] =
    if xIn.isEmpty then throw new IllegalArgumentException("empty softmax")
    val x=xIn.clone(); var mx=Float.NegativeInfinity
    for v<-x do { if !java.lang.Float.isFinite(v) then throw new IllegalArgumentException("invalid softmax scores"); mx=math.max(mx,v) }
    var sum=0f; var i=0; while i<x.length do { x(i)=math.exp((x(i)-mx).toDouble).toFloat; sum+=x(i); i+=1 }
    if !java.lang.Float.isFinite(sum)||sum==0 then throw new IllegalArgumentException("invalid softmax scores")
    i=0; while i<x.length do { x(i)/=sum; i+=1 }; x
  final case class SplitResult(qkv:Array[Float],z:Array[Float],b:Array[Float],a:Array[Float])
  def splitNext(packed:Array[Float],ba:Array[Float],nkL:Long,nvL:Long,dkL:Long,dvL:Long):SplitResult =
    val nk=nkL.toInt; val nv=nvL.toInt; val dk=dkL.toInt; val dv=dvL.toInt
    if nk==0||nv%nk!=0 then throw new IllegalArgumentException("linear value head count must be a multiple of key head count")
    if packed.length!=2*(nk*dk+nv*dv) then throw new IllegalArgumentException("in_proj_qkvz size")
    if ba.length!=2*nv then throw new IllegalArgumentException("in_proj_ba size")
    val group=nv/nk; val vg=group*dv
    val qkv=new Array[Float](2*nk*dk+nv*dv); val z=new Array[Float](nv*dv); val b=new Array[Float](nv); val a=new Array[Float](nv)
    var zi=0; var i=0
    while i<nk do
      val base=i*2*(dk+vg); val kk=(nk+i)*dk; val vv=2*nk*dk+i*vg
      System.arraycopy(packed,base,qkv,i*dk,dk); System.arraycopy(packed,base+dk,qkv,kk,dk); System.arraycopy(packed,base+2*dk,qkv,vv,vg); System.arraycopy(packed,base+2*dk+vg,z,zi,vg); zi+=vg; i+=1
    var h=0; while h<nk do { val base=h*2*group; var j=0; while j<group do { b(h*group+j)=ba(base+j); a(h*group+j)=ba(base+group+j); j+=1 }; h+=1 }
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
  def nextRoutes(ids:Array[Int],weights:Array[Float],rowLens:Array[Int],cursorsIn:Array[Int]):NextRoutesResult =
    val cursors=cursorsIn.clone(); val nrows=rowLens.length
    val tops=ArrayBuffer.empty[Array[Int]]; val topsW=ArrayBuffer.empty[Array[Float]]
    var off=0; var r=0; while r<nrows do { val len=rowLens(r); tops+=ids.slice(off,off+len); topsW+=weights.slice(off,off+len); off+=len; r+=1 }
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
  // qwen/mlp routing + resident block sizing (mlp.rs / resident.rs)
  def mlpRouteTopk(logits:Array[Float],k:Int):Array[Int]=Codecs.routeTopkIds(logits,k)
  def blockScratchBytes(hidden:Int,intermediate:Int,experts:Int):Long =
    try math.multiplyExact(hidden.toLong,intermediate)*4+experts.toLong*16 catch case _:ArithmeticException=> throw new IllegalArgumentException("tensor dimensions overflow")
