package org.bytedeco.inferpeak
import java.lang.Math.{sqrt,exp,abs,max,min,floor,ceil}
import scala.collection.mutable.ArrayBuffer

object Codecs:
  def bf16ToF32(bits:Int):Float = java.lang.Float.intBitsToFloat((bits&0xffff)<<16)
  def f32ToBf16(v:Float):Int = { val bits=java.lang.Float.floatToRawIntBits(v); val lsb=(bits>>>16)&1; ((bits+0x7fff+lsb)>>>16)&0xffff }
  def f32ToF16(v:Float):Int =
    val bits=java.lang.Float.floatToRawIntBits(v); val sign=(bits>>>16)&0x8000; var exp=(bits>>>23)&0xff; val mant=bits&0x7fffff
    if exp==255 then return sign|0x7c00|(if mant!=0 then 0x0200 else 0)
    var e=exp-127+15
    if e>=31 then return sign|0x7bff
    if e<=0 then
      if e < -10 then return sign
      val m=(mant|0x800000)>>(1-e); val rounded=(m+0x1000+((m>>>13)&1))>>>13; return sign|rounded
    var rounded=mant+0x1000+((mant>>>13)&1)
    if rounded>=0x800000 then { val e2=e+1; if e2>=31 then return sign|0x7bff else return sign|((e2&0xffff)<<10) }
    sign|((e&0xffff)<<10)|((rounded>>>13)&0xffff)
  def f16ToF32(bits:Int):Float =
    val sign=((bits&0x8000)<<16); val exp=(bits>>>10)&0x1f; val mant=bits&0x3ff
    if exp==0 then
      if mant==0 then return java.lang.Float.intBitsToFloat(sign)
      val v=(mant*math.pow(2.0,-24)).toFloat; return if sign!=0 then -v else v
    if exp==31 then return java.lang.Float.intBitsToFloat(sign|0x7f800000|(mant<<13))
    java.lang.Float.intBitsToFloat(sign|(((exp-15+127)&0xffff)<<23)|(mant<<13))
  def f32ToUe8m0Ceil(scale:Float):Int =
    if !(scale > 0) || !java.lang.Float.isFinite(scale) then return 1
    val bits=java.lang.Float.floatToRawIntBits(scale); var e=(bits>>>23)&0xff; if (bits&0x7fffff)!=0 then e+=1
    max(1,min(254,e))
  def ue8m0ToF32(e:Int):Float = if e==0 then 5.8774718e-39f else java.lang.Float.intBitsToFloat((e&0xff)<<23)
  private val FP4TAB=Array(0f,0.5f,1f,1.5f,2f,3f,4f,6f,-0f,-0.5f,-1f,-1.5f,-2f,-3f,-4f,-6f)
  def fp4ToF32(c:Int):Float = FP4TAB(c&15)
  def f32ToFp4(x:Float):Int =
    val sign=if x<0 then 8 else 0; val a=abs(x)
    val mag = if a<0.25f then 0 else if a<=0.75f then (if a==0.25f then 0 else if a==0.75f then 2 else 1)
      else if a<1.25f then 2 else if a<=1.75f then (if a==1.25f then 2 else if a==1.75f then 4 else 3)
      else if a<2.5f then 4 else if a<=3.5f then (if a==2.5f then 4 else if a==3.5f then 6 else 5)
      else if a<5f then 6 else 7
    sign|mag
  def fp8ToF32(code:Int):Float =
    val s=(code>>>7)&1; val e=(code>>>3)&15; val m=code&7
    if e==15&&m==7 then return Float.NaN
    val v = if e==0 then (m/8f)*math.pow(2,-6).toFloat else (1+m/8f)*math.pow(2.0,e-7).toFloat
    if s!=0 then -v else v
  private val FP8POS: Array[Float] = Array.tabulate(127){ i => val e=i>>>3; val m=i&7; val p=if e==0 then -6 else e-7; val sc=java.lang.Float.intBitsToFloat((p+127)<<23); if e==0 then (m*0.125f)*sc else (1+m*0.125f)*sc }
  def f32ToFp8(x:Float):Int =
    val sign=if x<0 then 0x80 else 0; val a=abs(x)
    if a>=448f then return sign|0x7e
    if a==0 then return sign
    var lo=0; var hi=126; while lo<hi do { val mid=(lo+hi)>>>1; if FP8POS(mid)<a then lo=mid+1 else hi=mid }
    var best=lo
    if lo>0 then { val dlo=abs(a-FP8POS(lo)); val dp=abs(a-FP8POS(lo-1)); if dp<dlo||(dp==dlo&&((lo-1)&1)==0) then best=lo-1 }
    sign|best
  def rustRound(v:Float):Float = if v>=0 then floor(v+0.5f).toFloat else ceil(v-0.5f).toFloat
  def roundClamp(v:Float,lo:Float,hi:Float):Float = max(lo,min(hi,rustRound(v)))
  def checkFinite(a:Array[Float]):Unit = { var i=0; while i<a.length do { if !java.lang.Float.isFinite(a(i)) then throw new IllegalArgumentException(s"non-finite value at $i: ${a(i)}"); i+=1 } }
  def checkFinite1(v:Float):Unit = if !java.lang.Float.isFinite(v) then throw new IllegalArgumentException(s"non-finite value: $v")
  def greedyToken(logits:Array[Float]):Int =
    if logits==null||logits.isEmpty then throw new IllegalArgumentException("invalid vocabulary size")
    var b=Float.NegativeInfinity
    for v <- logits do { val s=if java.lang.Float.isFinite(v) then v else Float.PositiveInfinity; if s>b then b=s }
    if !java.lang.Float.isFinite(b) then throw new IllegalArgumentException("non-finite logit")
    var i=0; while i<logits.length do { if java.lang.Float.isFinite(logits(i))&&logits(i)==b then return i; i+=1 }
    throw new IllegalArgumentException("finite maximum exists")
  def sigmoid(x:Float):Float = (1f/(1f+exp(-x.toDouble).toFloat))
  def siluVec(x:Array[Float]):Array[Float] = x.map{ v => checkFinite1(v); v*sigmoid(v) }
  def softmax(x:Array[Float]):Array[Float] =
    if x.isEmpty then throw new IllegalArgumentException("empty softmax")
    var mx=Float.NegativeInfinity
    for v <- x do { if !java.lang.Float.isFinite(v) then throw new IllegalArgumentException("non-finite logit"); mx=max(mx,v) }
    var den=0.0; var i=0; val o=new Array[Float](x.length)
    while i<x.length do { den+=exp((x(i)-mx).toDouble); i+=1 }
    i=0; while i<x.length do { o(i)=(exp((x(i)-mx).toDouble)/den).toFloat; i+=1 }
    o
  def groupedRmsNorm(x:Array[Float],off:Array[Float],eps:Float):Array[Float] =
    if x.isEmpty||x.length!=off.length||x.length%4!=0 then throw new IllegalArgumentException("invalid Qwen4 grouped RMSNorm dimensions")
    checkFinite(x); checkFinite(off); val d=x.length/4; val o=new Array[Float](x.length)
    for s <- 0 until 4 do
      var ms=0f; var i=0; while i<d do { val v=x(s*d+i); ms+=v*v; i+=1 }; ms/=d
      if !java.lang.Float.isFinite(ms) then throw new IllegalArgumentException("non-finite Qwen4 RMSNorm mean square")
      val inv=(1.0/sqrt((ms+eps).toDouble)).toFloat; i=0; while i<d do { o(s*d+i)=x(s*d+i)*inv*(1f+off(s*d+i)); i+=1 }
    o
  def hcMix(normed:Array[Float],up:Array[Float]):Array[Float] =
    if up.length!=normed.length||up.isEmpty||up.length%4!=0 then throw new IllegalArgumentException("invalid Qwen4 input mix dimensions")
    checkFinite(normed); checkFinite(up); val d=up.length/4; val m=new Array[Float](d)
    for s <- 0 until 4 do { var i=0; while i<d do { m(i)+=normed(s*d+i)*sigmoid(up(s*d+i))/4f; i+=1 } }
    m
  def hcInject(residual:Array[Float],x:Array[Float],logits:Array[Float]):Array[Float] =
    if logits.length!=4 then throw new IllegalArgumentException("invalid Qwen4 block injection dimensions")
    if x.isEmpty||residual.length!=x.length*4 then throw new IllegalArgumentException("invalid Qwen4 block injection dimensions")
    checkFinite(x); val r=residual.clone()
    for s <- 0 until 4 do { val sc=2f*sigmoid(logits(s)/4f); var i=0; while i<x.length do { r(s*x.length+i)+=sc*x(i); i+=1 } }
    r
  def pleGate(key:Array[Float],query:Array[Float],value:Array[Float]):Array[Float] =
    val d=value.length
    if d==0||key.length!=query.length||key.length!=d*4 then throw new IllegalArgumentException("invalid Qwen4 PLE projection dimensions")
    checkFinite(key); checkFinite(query); checkFinite(value); val o=new Array[Float](key.length)
    for s <- 0 until 4 do
      var dot=0f; var i=0; while i<d do { dot+=key(s*d+i)*query(s*d+i); i+=1 }; dot/=(sqrt(d.toDouble).toFloat)
      val score=if dot==0 then 0f else (math.signum(dot)*sqrt(max(abs(dot),1e-6f).toDouble)).toFloat
      val sc=sigmoid(score); i=0; while i<d do { o(s*d+i)=value(i)*sc; i+=1 }
    o
  def routeTopkIds(logits:Array[Float],k:Int):Array[Int] =
    if k<=0||k>logits.length then throw new IllegalArgumentException("invalid num_experts_per_tok")
    for v <- logits do if !java.lang.Float.isFinite(v) then throw new IllegalArgumentException("invalid router logits")
    logits.indices.toArray.sortBy(i=>(-logits(i),i)).take(k)
  def routeTopkWeights(logits:Array[Float],k:Int,normalize:Boolean):Array[Float] =
    val ids=routeTopkIds(logits,k); val probs=softmax(logits); val w=new Array[Float](k); var mass=0f
    var i=0; while i<k do { w(i)=probs(ids(i)); mass+=w(i); i+=1 }
    if normalize then { i=0; while i<k do { w(i)/=mass; i+=1 } }
    w
  def shortconvPush(weights:Array[Float],kernel:Int,dilation:Int,history:Array[Float],channels:Int,x:Array[Float]):Array[Float] =
    if channels<=0||kernel<=0||dilation<=0||weights.length!=kernel*channels then throw new IllegalArgumentException("invalid ShortConv weights")
    checkFinite(weights); checkFinite(x)
    if history.length%channels!=0 then throw new IllegalArgumentException("invalid ShortConv history")
    val planes=Array.ofDim[Float](kernel,channels); var p=0
    var tap=kernel-1; while tap>=0 do { var c=0; while c<channels do { planes(p)(c)=weights(c*kernel+tap); c+=1 }; p+=1; tap-=1 }
    val sel=ArrayBuffer.empty[Array[Float]]; val histRows=history.length/channels; var pos=0
    while pos<1+histRows && sel.size<kernel do { if pos==0 then sel+=x else { val r=pos-1; sel+=history.slice(r*channels,(r+1)*channels) }; pos+=dilation }
    val o=new Array[Float](channels)
    var i=0; while i<min(kernel,sel.size) do { val samp=sel(i); var c=0; while c<channels do { o(c)+=planes(i)(c)*samp(c); c+=1 }; i+=1 }
    var c=0; while c<channels do { o(c)=o(c)*sigmoid(o(c)); c+=1 }
    o
  def lookaheadCounters(idsIn:Array[Int],digits:Array[Int],cap:Long):Array[Int] =
    if digits==null||digits.length!=10 then throw new IllegalArgumentException("invalid digit ids")
    if cap<0 then throw new IllegalArgumentException("invalid lookahead cap")
    var ids=idsIn.toList
    def isDigit(t:Int)=digits.contains(t)
    var end = -1; var i=0; while i<min(33,ids.size) do { if end<0&&isDigit(ids(ids.size-1-i)) then end=i; i+=1 }
    if end<=0 then return null
    val sep=ids.takeRight(end); val values=new Array[Long](3); var cur=ids
    var vi=0; while vi<3 do
      if cur.size<sep.size||cur.takeRight(sep.size)!=sep then return null
      cur=cur.dropRight(sep.size)
      var len=0; while len<20&&len<cur.size&&isDigit(cur(cur.size-1-len)) do len+=1
      if len<1||len>19 then return null
      val field=cur.takeRight(len)
      if len>1&&field.head==digits(0) then return null
      var v=0L; var ok=true
      for id <- field do { val d=digits.indexOf(id); if d<0 then ok=false else try v=Math.addExact(Math.multiplyExact(v,10L),d.toLong) catch { case _:ArithmeticException => ok=false } }
      if !ok then return null
      values(vi)=v; cur=cur.dropRight(len); vi+=1
    val last=values(0); val step=last-values(1)
    if values(1)-values(2)!=step||step==0 then return null
    val out=ArrayBuffer.empty[Int]; var lastV=last
    while out.size<cap do
      var nxt=0L; try nxt=Math.addExact(lastV,step) catch { case _:ArithmeticException => return out.toArray }
      if nxt<0 then return out.toArray
      val chain=nxt.toString.map(c=>digits(c-'0')).toList++sep
      out ++= chain.take((cap-out.size).toInt); lastV=nxt
    out.toArray
  def lookaheadPropose(history:Array[Int],newToks:Array[Int],cap:Int,vocab:Int,digits:Array[Int]):Array[Int] =
    if cap<0||vocab<=0 then throw new IllegalArgumentException("invalid lookahead args")
    val ids=(history.takeRight(min(512,history.length))++newToks).toList
    if digits!=null then { val r=lookaheadCounters(ids.toArray,digits,cap.toLong); if r!=null then return r }
    val n=ids.size
    var period=1; while period<=min(n/3,32) do
      val last=n-period; var ok=true; var i=last
      while ok&&i<n do { if ids(i)-ids(i-period)!=ids(i-period)-ids(i-2*period) then ok=false; i+=1 }
      if ok then
        val work=ArrayBuffer.empty[Int] ++= ids; var j=last
        while j<last+cap do { val tok=work(j).toLong+(work(j)-work(j-period)).toLong; if tok<0||tok>=vocab then j=last+cap else { work+=tok.toInt; j+=1 } }
        return work.drop(n).toArray
      period+=1
    var len=min(n-1,32); while len>=3 do
      val suffix=ids.takeRight(len); var start = -1; var s=0
      while s+len<=n-1 do { if ids.slice(s,s+len)==suffix then start=s; s+=1 }
      if start>=0 then
        val work=ArrayBuffer.empty[Int] ++= ids; var i=start+len
        while i<start+len+cap&&i<work.size do { work+=work(i); i+=1 }
        return work.drop(n).toArray
      len-=1
    Array.emptyIntArray
  def moeReference(width:Int,hidden:Int,experts:Int,topK:Int,router:Array[Float],packed:Array[Byte],scales:Array[Float],input:Array[Float]):Array[Float] =
    if width<=0||hidden<=0||experts<=0||topK<=0||topK>experts then throw new IllegalArgumentException(s"invalid MoE shape width=$width hidden=$hidden experts=$experts top_k=$topK")
    if width%32!=0||hidden%32!=0 then throw new IllegalArgumentException("width and hidden must be positive multiples of 32")
    val ml=width*hidden
    if router.length!=experts*width then throw new IllegalArgumentException(s"router len ${router.length} != ${experts*width}")
    if packed.length!=experts*3*ml/2 then throw new IllegalArgumentException(s"packed len ${packed.length} != ${experts*3*ml/2}")
    if scales.length!=experts*3*(ml/32) then throw new IllegalArgumentException(s"scales len ${scales.length} != ${experts*3*(ml/32)}")
    if input.length!=width then throw new IllegalArgumentException(s"input len ${input.length} != width $width")
    checkFinite(router); checkFinite(scales); checkFinite(input)
    val lg=Array.tabulate(experts){ e => var s=0f; var i=0; while i<width do { s+=router(e*width+i)*input(i); i+=1 }; s }
    val order=(0 until experts).toArray.sortBy(e=>(-lg(e),e))
    val sel=order.take(topK); val maxL=lg(sel(0)); val nums=sel.map(e=>exp((lg(e)-maxL).toDouble).toFloat); val den=nums.sum
    def qdot(start:Int,x:Array[Float]):Float = { var sum=0f; var col=0; while col<x.length do { val idx=start+col; val b=packed(idx/2)&0xff; val nib=(b>>>(4*(idx%2)))&15; val w=(nib-8f)*scales(idx/32); sum+=w*x(col); col+=1 }; sum }
    val out=new Array[Float](width)
    for si <- sel.indices do
      val e=sel(si); val rw=nums(si)/den; val gateBase=e*3*ml; val upBase=gateBase+ml; val downBase=upBase+ml
      val active=new Array[Float](hidden)
      var hh=0; while hh<hidden do { val g=qdot(gateBase+hh*width,input); val u=qdot(upBase+hh*width,input); val silu=g/(1f+exp(-g.toDouble).toFloat); active(hh)=silu*u; hh+=1 }
      var row=0; while row<width do { out(row)+=rw*qdot(downBase+row*hidden,active); row+=1 }
    checkFinite(out); out
