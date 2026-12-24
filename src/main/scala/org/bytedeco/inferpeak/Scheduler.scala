package org.bytedeco.inferpeak
import scala.math.{max, min, abs}
import scala.collection.mutable.{ArrayBuffer, HashMap, HashSet, Queue}
import org.json.JSONObject

final case class Feed(id:String, toks:Array[Int], emit:Boolean)
final case class SchedEvent(id:String, token:Option[Int], finished:Boolean, error:Option[String])

class Scheduler private(val vocab:Int, stop:List[Int], val ctx:Long, val maxSeq:Int, val budget:Int, var cap:Int):
  private final class SeqState(val id:String, val tokens:ArrayBuffer[Int], var fed:Int, val maxNew:Int):
    val promptLen=tokens.size; var emitted=0
  private final class Row(val seq:SeqState, val chunk:Array[Int], val emit:Boolean)
  private val stopSet=stop.toSet
  private val waiting=Queue.empty[SeqState]
  private val running=ArrayBuffer.empty[SeqState]
  private val pending=ArrayBuffer.empty[String]
  private val cache=Queue.empty[Array[Int]]
  private var hits=0L; private var misses=0L; private var readTokens=0L; private var poisoned=""
  private var planRows:List[Row]=null
  private var lastMissLcp=0; private var lastMissCachedLen=0
  private def checkPoison():Unit = if poisoned.nonEmpty then throw new IllegalStateException("scheduler invalid after internal failure: "+poisoned)
  private def lcp(a:Seq[Int],b:Seq[Int]):Int = { var i=0; while i<min(a.size,b.size)&&a(i)==b(i) do i+=1; i }
  private def cacheInsert(toks:Array[Int]):Unit =
    if cap>0&&toks.nonEmpty then { cache.dequeueAll(_.sameElements(toks)); while cache.size>=cap do cache.dequeue(); cache.enqueue(toks.clone()) }
  def submit(id:String,toksArr:Array[Int],maxNew:Int):Int =
    checkPoison()
    if waiting.exists(_.id==id)||running.exists(_.id==id)||pending.exists(_.contains("\"id\":"+JSONObject.quote(id))) then throw new IllegalArgumentException("duplicate request id: "+id)
    for t <- toksArr do if t>=vocab then throw new IllegalArgumentException(s"token $t outside vocabulary of size $vocab")
    var cachedLen=0
    if cap>0&&toksArr.nonEmpty&&maxNew>0 then
      var bestIdx = -1; var bestLen = -1; var idx=0
      for e <- cache do { if e.nonEmpty then { val l=lcp(toksArr.toSeq,e.toSeq); if l==e.size&&e.size<toksArr.size&&e.size>bestLen then {bestIdx=idx;bestLen=e.size} }; idx+=1 }
      if bestIdx>=0 then { val ent=cache.toSeq(bestIdx); cache.dequeueAll(_.sameElements(ent)); cachedLen=ent.size; hits+=1; readTokens+=ent.size }
      if cachedLen==0 then misses+=1
    lastMissLcp=0; lastMissCachedLen=0
    if cachedLen==0&&cap>0 then for e <- cache do { val l=lcp(toksArr.toSeq,e.toSeq); if l>lastMissLcp||(l==lastMissLcp&&l>0&&e.size>lastMissCachedLen) then {lastMissLcp=l;lastMissCachedLen=e.size} }
    waiting.enqueue(new SeqState(id,ArrayBuffer.from(toksArr.toSeq),cachedLen,maxNew)); cachedLen
  def submitWithCache(id:String,toks:Array[Int],maxNew:Int):Array[Long] = { val c=submit(id,toks,maxNew); Array(c.toLong,lastMissLcp.toLong,lastMissCachedLen.toLong) }
  def plan():List[Feed] =
    checkPoison()
    if planRows==null then
      while running.size<maxSeq&&waiting.nonEmpty do running+=waiting.dequeue()
      var left=budget; val rows=ArrayBuffer.empty[Row]
      for seq <- running do { val remain=max(0,seq.tokens.size-seq.fed); val take=min(left,remain); val chunk=seq.tokens.slice(seq.fed,seq.fed+take).toArray; left-=take; val emit=(seq.fed+take==seq.tokens.size&&seq.emitted<seq.maxNew&&(take>0||seq.tokens.isEmpty)); rows+=new Row(seq,chunk,emit) }
      planRows=rows.toList
    planRows.map(r=>Feed(r.seq.id,r.chunk,r.emit))
  def commit(next:Map[String,Int]):List[SchedEvent] =
    checkPoison()
    if planRows==null then { poisoned="commit without plan"; throw new IllegalStateException(poisoned) }
    val rows=planRows; planRows=null
    try
      val events=ArrayBuffer.empty[SchedEvent]
      for p <- pending do { val o=new JSONObject(p); val tok=if o.isNull("token") then None else Some(o.optInt("token")); val err=if o.isNull("error") then None else Some(o.optString("error")); events+=SchedEvent(o.getString("id"),tok,o.optBoolean("finished",false),err) }
      pending.clear()
      for row <- rows do
        val seq=row.seq; if !running.contains(seq) then throw new IllegalStateException("planned sequence disappeared")
        seq.fed+=row.chunk.length
        if row.emit then
          val nt=next.getOrElse(seq.id,throw new IllegalStateException("missing next token for "+seq.id))
          seq.emitted+=1; val fin=stopSet.contains(nt)||seq.emitted>=seq.maxNew
          events+=SchedEvent(seq.id,Some(nt),fin,None)
          if fin then { cacheInsert(seq.tokens.take(min(seq.fed,seq.tokens.size)).toArray); running-=seq }
          else seq.tokens+=nt
      events.toList
    catch case e:RuntimeException => { if poisoned.isEmpty then poisoned=e.getMessage; planRows=null; throw e }
  def cancel(id:String):Boolean =
    checkPoison(); var found:SeqState=null
    waiting.dequeueAll(s=>{ if s.id==id then {found=s;true} else false })
    if found==null then { val pos=running.indexWhere(_.id==id); if pos>=0 then { found=running.remove(pos) } }
    if found==null then throw new IllegalArgumentException("unknown request id: "+id)
    if found.fed>0 then cacheInsert(found.tokens.take(min(found.fed,found.tokens.size)).toArray)
    planRows=null; val o=new JSONObject(); o.put("id",id); o.put("token",JSONObject.NULL); o.put("finished",true); o.put("error","cancelled"); pending+=o.toString(); true
  def isEmpty:Boolean = waiting.isEmpty&&running.isEmpty&&pending.isEmpty
  def statsJson:String = { val o=new JSONObject(); o.put("capacity",cap); o.put("entries",cache.size); o.put("hits",hits); o.put("misses",misses); o.put("cached_tokens_read",readTokens); o.put("max_model_len",ctx); o.put("max_sequences",maxSeq); o.toString }
  def setPrefixCapacity(c:Int):Unit={ cap=max(0,c); while cache.size>cap do cache.dequeue() }
  def clearPrefix():Unit=cache.clear()
  def close():Unit={ waiting.clear(); running.clear() }

object Scheduler:
  def create(vocab:Int,stop:List[Int],ctx:Long,maxSeq:Int,budget:Int,cap:Int):Scheduler =
    if vocab<=0||maxSeq<=0||budget<=0 then throw new IllegalArgumentException("max_sequences must be between 1 and i32::MAX - 1")
    new Scheduler(vocab, if stop==null then Nil else stop.filter(t=>t>=0&&t<vocab), max(0L,ctx), maxSeq, budget, max(0,cap))
  def stateless():Scheduler=new Scheduler(1,Nil,0,1,1,0)
  def multimodalLcp(ta:Array[Int],ka:Array[Long],tb:Array[Int],kb:Array[Long]):Int =
    if ka.length%3!=0||kb.length%3!=0 then throw new IllegalArgumentException("invalid image span keys")
    var l=0; while l<min(ta.length,tb.length)&&ta(l)==tb(l) do l+=1
    def spans(k:Array[Long])=(for i <- (0 until k.length by 3) if k(i)<l yield Array(k(i),k(i+1),k(i+2))).toList
    val ak=spans(ka); val bk=spans(kb)
    if ak.isEmpty&&bk.isEmpty then return l
    var ia=0; var ib=0
    while true do
      val a=if ia<ak.size then {val x=ak(ia); ia+=1; Some(x)} else None
      val b=if ib<bk.size then {val x=bk(ib); ib+=1; Some(x)} else None
      (a,b) match
        case (Some(x),Some(y)) => if !x.sameElements(y) then { l=min(l,min(x(0),y(0)).toInt); return l }; if x(0)+x(1)>l then { l=x(0).toInt; return l }
        case (Some(x),None) => l=min(l,x(0).toInt); return l
        case (None,Some(y)) => l=min(l,y(0).toInt); return l
        case (None,None) => return l
    l
  def trimSnapshots(posIn:Array[Long],maxKeep:Long):Array[Long] =
    if maxKeep<=0 then return Array.emptyLongArray
    var v=posIn.toBuffer
    if v.size<=maxKeep then return v.toArray
    if maxKeep==1 then return Array(v.last)
    val first=v.remove(0); val keepTail=maxKeep-1; val dropN=max(0L,v.size-keepTail).toInt
    var i=0; while i<dropN do { v.remove(0); i+=1 }
    (first::v.toList).toArray
  def selectPrefillCheckpoints(rawIn:Array[Long],cachedLen:Long,promptLen:Long):Array[Long] =
    if promptLen<=cachedLen+2 then return Array.emptyLongArray
    val minGap=if promptLen-cachedLen>=1024 then 256L else 1L
    var cands=rawIn.filter(cp=>cp>cachedLen&&cp<promptLen).sorted.distinct.toBuffer
    val firstSem=cands.headOption; val lastSem=if cands.nonEmpty&&promptLen-cands.last>=4 then Some(cands.last) else None
    val periodicStart=firstSem.getOrElse(cachedLen)
    if promptLen-periodicStart>=8192 then
      var pp=((periodicStart/4096)+1)*4096
      while pp+1024<promptLen do { if !cands.exists(c=>abs(c-pp)<1024) then cands+=pp; pp+=4096 }
    cands=cands.sorted.distinct.toBuffer
    if cands.isEmpty then return Array.emptyLongArray
    val spaced=ArrayBuffer.empty[Long]
    for cp <- cands do
      val anchor=firstSem.contains(cp)||lastSem.contains(cp)
      if !( !anchor&&promptLen-cachedLen>=1024&&(cp-cachedLen<minGap||promptLen-cp<minGap)) then
        if spaced.isEmpty||anchor||cp-spaced.last>=minGap then spaced+=cp
    val outv =
      if spaced.size>5 then
        val res=ArrayBuffer.empty[Long]; val first=firstSem.getOrElse(spaced.head); val mid=spaced(spaced.size/2); val tail=spaced.takeRight(3)
        res+=first; if mid>first&&mid<tail.head then res+=mid; for t <- tail do if t>res.last then res+=t; res.toList
      else spaced.toList
    outv.toArray
  def validateOptions(maxSeq:Long,tokenBudget:Long,lookahead:Long,hasDflash:Boolean,maxDrafts:Long):Unit =
    if maxSeq==0||maxSeq>=Int.MaxValue then throw new IllegalArgumentException("max_sequences must be between 1 and i32::MAX - 1")
    if tokenBudget==0||tokenBudget>Int.MaxValue then throw new IllegalArgumentException("token_budget must be between 1 and i32::MAX")
    if hasDflash&&(lookahead==0||lookahead>maxDrafts) then throw new IllegalArgumentException(s"DFlash2 max_drafts must be between 1 and $maxDrafts")
