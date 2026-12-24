package org.bytedeco.inferpeak
import java.lang.Math.{sqrt,exp,abs,max,min,floor,ceil}
import scala.collection.mutable.ArrayBuffer
import org.bytedeco.pytorch.{DoubleOptional, Tensor, TensorOptional}
import org.bytedeco.pytorch.global.torch

/** Tensor-first codec kernels (replica of inferrax quant.rs / qwen4 math.rs
  * scalar codecs + fused vector ops).
  *
  * Primary API works on `org.bytedeco.pytorch.Tensor`. Scalar helpers remain
  * for bit-level packing/unpacking boundaries only. `Array[Float]` is never
  * a compute input/output type here (token-id sequences in lookahead are the
  * documented id boundary). */
object Codecs:
  def bf16ToF32(bits:Int):Float = java.lang.Float.intBitsToFloat((bits&0xffff)<<16)
  def f32ToBf16(v:Float):Int = { val bits=java.lang.Float.floatToRawIntBits(v); val lsb=(bits>>>16)&1; ((bits+0x7fff+lsb)>>>16)&0xffff }
  def f32ToF16(v:Float):Int =
    val bits=java.lang.Float.floatToRawIntBits(v); val sign=(bits>>>16)&0x8000; var e0=(bits>>>23)&0xff; val mant=bits&0x7fffff
    if e0==255 then return sign|0x7c00|(if mant!=0 then 0x0200 else 0)
    var e=e0-127+15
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
  def sigmoid(x:Float):Float = (1f/(1f+exp(-x.toDouble).toFloat))

  // ---- Tensor vector API (default) ----
  def checkFinite(t: Tensor): Unit = Tensors.assertFinite(t, "tensor")
  def greedyToken(logits: Tensor): Int =
    if logits == null || logits.numel() == 0 then throw new IllegalArgumentException("invalid vocabulary size")
    // scalar boundary: exactly one token crosses to host; scan keeps original
    // first-finite-maximum semantics.
    val a = Tensors.toFloatArray(logits)
    var b=Float.NegativeInfinity
    for v <- a do { val s=if java.lang.Float.isFinite(v) then v else Float.PositiveInfinity; if s>b then b=s }
    if !java.lang.Float.isFinite(b) then throw new IllegalArgumentException("non-finite logit")
    var i=0; while i<a.length do { if java.lang.Float.isFinite(a(i))&&a(i)==b then return i; i+=1 }
    throw new IllegalArgumentException("finite maximum exists")
  def siluVec(x: Tensor): Tensor = { checkFinite(x); torch.silu(x) }
  def softmax(x: Tensor): Tensor =
    if x == null || x.numel() == 0 then throw new IllegalArgumentException("empty softmax")
    checkFinite(x)
    val dim = if x.dim() <= 1 then 0L else x.dim() - 1
    torch.softmax(x, dim)
  def groupedRmsNorm(x: Tensor, off: Tensor, eps: Float): Tensor =
    if x == null || x.numel() == 0 || x.numel() != off.numel() || x.numel() % 4 != 0 then throw new IllegalArgumentException("invalid Qwen4 grouped RMSNorm dimensions")
    checkFinite(x); checkFinite(off)
    val d = x.numel() / 4
    val xv = x.reshape(4L, d)
    val w = off.add(new org.bytedeco.pytorch.Scalar(1.0))
    try torch.rms_norm(xv, Array(d), new TensorOptional(w), new DoubleOptional(eps.toDouble))
    finally { xv.close(); w.close() }
  def hcMix(normed: Tensor, up: Tensor): Tensor =
    if up == null || normed == null || up.numel() != normed.numel() || up.numel() == 0 || up.numel() % 4 != 0 then throw new IllegalArgumentException("invalid Qwen4 input mix dimensions")
    checkFinite(normed); checkFinite(up)
    val d = up.numel() / 4
    val nv = normed.reshape(4L, d); val uv = up.reshape(4L, d)
    try
      val s = uv.sigmoid()
      try { val p = nv.mul(s); try { val sum = p.sum(0L); try sum.div(new org.bytedeco.pytorch.Scalar(4.0)) finally sum.close() } finally p.close() }
      finally s.close()
    finally { nv.close(); uv.close() }
  def hcInject(residual: Tensor, x: Tensor, logits: Tensor): Tensor =
    if logits == null || logits.numel() != 4 then throw new IllegalArgumentException("invalid Qwen4 block injection dimensions")
    if x == null || x.numel() == 0 || residual.numel() != x.numel() * 4 then throw new IllegalArgumentException("invalid Qwen4 block injection dimensions")
    checkFinite(x); checkFinite(residual); checkFinite(logits)
    val d = x.numel()
    val rv = residual.reshape(4L, d)
    val scaled = logits.div(new org.bytedeco.pytorch.Scalar(4.0))
    try
      val sig = scaled.sigmoid()
      try
        val sc = sig.mul(new org.bytedeco.pytorch.Scalar(2.0))
        try
          val col = sc.reshape(4L, 1L)
          try { val add = col.mul(x); try rv.add(add) finally add.close() } finally col.close()
        finally sc.close()
      finally sig.close()
    finally { scaled.close(); rv.close() }
  def pleGate(key: Tensor, query: Tensor, value: Tensor): Tensor =
    val d = if value == null then 0L else value.numel()
    if d == 0 || key.numel() != query.numel() || key.numel() != d * 4 then throw new IllegalArgumentException("invalid Qwen4 PLE projection dimensions")
    checkFinite(key); checkFinite(query); checkFinite(value)
    val kv = key.reshape(4L, d); val qv = query.reshape(4L, d)
    try
      val prod = kv.mul(qv)
      try
        val dot0 = prod.sum(1L)
        try
          val dot = dot0.div(new org.bytedeco.pytorch.Scalar(math.sqrt(d.toDouble)))
          try
            val sc0 = dot.abs().clamp_min(new org.bytedeco.pytorch.Scalar(1e-6))
            try
              val root = sc0.sqrt()
              try
                val signed = dot.sign().mul(root)
                try
                  val s = signed.sigmoid()
                  try { val col = s.reshape(4L, 1L); try col.mul(value) finally col.close() } finally s.close()
                finally signed.close()
              finally root.close()
            finally sc0.close()
          finally dot.close()
        finally dot0.close()
      finally prod.close()
    finally { kv.close(); qv.close() }
  def routeTopkIds(logits: Tensor, k: Int): Array[Int] =
    if k <= 0 || k > logits.numel() then throw new IllegalArgumentException("invalid num_experts_per_tok")
    checkFinite(logits)
    val kk = math.min(k.toLong, logits.numel())
    val pair = torch.topk(logits.reshape(-1L), kk, -1L, true, true)
    try Tensors.toIntArray(pair.get1()) finally pair.close()
  def routeTopkWeights(logits: Tensor, k: Int, normalize: Boolean): Tensor =
    checkFinite(logits)
    val kk = math.min(k.toLong, logits.numel())
    val pair = torch.topk(logits.reshape(-1L), kk, -1L, true, true)
    try
      val vals = pair.get0()
      if normalize then
        val sum = vals.sum()
        try vals.div(sum) finally sum.close()
      else vals.clone()
    finally pair.close()
  def shortconvPush(weights: Tensor, kernel: Int, dilation: Int, history: Tensor, channels: Int, x: Tensor): Tensor =
    if channels <= 0 || kernel <= 0 || dilation <= 0 || weights.numel() != kernel.toLong * channels then throw new IllegalArgumentException("invalid ShortConv weights")
    checkFinite(weights); checkFinite(x)
    if history != null && history.numel() % channels != 0 then throw new IllegalArgumentException("invalid ShortConv history")
    // weights[chan*K + tap] -> planes[p][c] with tap = K-1-p == flip(t) of [C,K]
    val wv = weights.reshape(channels.toLong, kernel.toLong)
    val planesT = try { val f = wv.flip(1L); try f.t() finally f.close() } finally wv.close()
    try
      val histRows = if history == null then 0L else history.numel() / channels
      val rows = scala.collection.mutable.ArrayBuffer.empty[Tensor]
      val selIdx = scala.collection.mutable.ArrayBuffer.empty[Long]
      var p = 0
      while p < kernel && (p == 0 || (p.toLong * dilation - 1) < histRows) do
        selIdx += p.toLong * dilation; p += 1
      val hist2 = if history == null || history.numel() == 0 then null else history.reshape(-1L, channels.toLong)
      try
        val all = if hist2 == null then x.reshape(1L, channels.toLong).clone() else Tensors.cat(Seq(x.reshape(1L, channels.toLong), hist2), 0L)
        // NOTE: reshape views above are closed by cat-consumers via GC/root handles; keep explicit below.
        try
          val idx = Tensors.tensorOfLongs(selIdx.toArray)
          try
            val sel = all.index_select(0L, idx)
            try
              val pl = planesT.narrow(0L, 0L, selIdx.size.toLong)
              try { val prod = pl.mul(sel); try { val s = prod.sum(0L); try torch.silu(s) finally s.close() } finally prod.close() }
              finally pl.close()
            finally sel.close()
          finally idx.close()
        finally all.close()
      finally if hist2 != null then hist2.close()
    finally planesT.close()

  // ---- lookahead: token-id boundary (ids, not compute data) ----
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

  /** MoE reference on Tensors. `packed`/`scales` are the raw checkpoint
    * boundary planes (MXINT4 nibbles + per-32 scales); they are unpacked once
    * into weight Tensors and all math is tensor matmul/silu. */
  def moeReference(width:Int,hidden:Int,experts:Int,topK:Int,router:Tensor,packed:Array[Byte],scales:Tensor,input:Tensor):Tensor =
    if width<=0||hidden<=0||experts<=0||topK<=0||topK>experts then throw new IllegalArgumentException(s"invalid MoE shape width=$width hidden=$hidden experts=$experts top_k=$topK")
    if width%32!=0||hidden%32!=0 then throw new IllegalArgumentException("width and hidden must be positive multiples of 32")
    val ml=width*hidden
    if router.numel()!=experts.toLong*width then throw new IllegalArgumentException(s"router len ${router.numel()} != ${experts*width}")
    if packed.length!=experts*3*ml/2 then throw new IllegalArgumentException(s"packed len ${packed.length} != ${experts*3*ml/2}")
    if scales.numel()!=experts.toLong*3*(ml/32) then throw new IllegalArgumentException(s"scales len ${scales.numel()} != ${experts*3*(ml/32)}")
    if input.numel()!=width then throw new IllegalArgumentException(s"input len ${input.numel()} != width $width")
    checkFinite(router); checkFinite(scales); checkFinite(input)
    val scaleArr = Tensors.toFloatArray(scales)
    def dequant(startElem:Int, rows:Int, cols:Int): Tensor =
      val out = new Array[Float](rows*cols)
      var r=0; while r<rows do { var c=0; while c<cols do { val idx=startElem+r*cols+c; val b=packed(idx/2)&0xff; val nib=(b>>>(4*(idx%2)))&15; out(r*cols+c)=(nib-8f)*scaleArr(idx/32); c+=1 }; r+=1 }
      val t = Tensors.tensorOfFloats(out); val v = t.reshape(rows.toLong, cols.toLong); t.close(); v
    val rv = router.reshape(experts.toLong, width.toLong)
    val logits = try rv.mv(input) finally rv.close()
    try
      val sel = routeTopkIds(logits, topK)
      val selT = Tensors.tensorOfLongs(sel.map(_.toLong))
      val selLogits = try logits.index_select(0L, selT) finally selT.close()
      val selProbs0 = softmax(selLogits); selLogits.close()
      val selProbs = Tensors.toFloatArray(selProbs0); selProbs0.close()
      var out: Tensor = Tensors.zeros(Array(width.toLong), torch.ScalarType.Float, null)
      var si = 0
      while si < sel.length do
        val e = sel(si); val rw = selProbs(si)
        val gateBase = e * 3 * ml; val upBase = gateBase + ml; val downBase = upBase + ml
        val gw = dequant(gateBase, hidden, width)
        val uw = dequant(upBase, hidden, width)
        val dw = dequant(downBase, width, hidden)
        val g = gw.mv(input); gw.close()
        val u = uw.mv(input); uw.close()
        val sg = torch.silu(g); g.close()
        val act = sg.mul(u); sg.close(); u.close()
        val d = dw.mv(act); dw.close(); act.close()
        val scaled = d.mul(new org.bytedeco.pytorch.Scalar(rw.toDouble)); d.close()
        val no = out.add(scaled); out.close(); scaled.close(); out = no
        si += 1
      checkFinite(out); out
    finally logits.close()
