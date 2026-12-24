package org.bytedeco.inferpeak
import java.io.ByteArrayOutputStream

/** Replica of vendor/surgecore pure helpers: cdiv, kind/page math,
  * zigzag varint codec, splitmix64 page-key chaining, record versions. */
object Surgecore:
  def cdiv(a:Long,b:Long):Long = if b==0 then 0L else Math.floorDiv(a+b-1,b)
  def kindFromCode(code:Int,w:Long):Int = code match { case 0|1|2=>code; case _=> -1 }
  def pagesPerShard(numPages:Int,dp:Int):Int =
    val d=if dp==0 then 1 else dp
    if d<=1||numPages<=0||numPages%d!=0 then -1 else numPages/d
  def putVarint(v:Long):Array[Byte] =
    val o=new ByteArrayOutputStream(); var z=(v<<1)^(v>>63)
    var done=false
    while !done do
      val b=(z&0x7f).toInt; z>>>=7
      if z!=0 then o.write(b|0x80) else { o.write(b); done=true }
    o.toByteArray
  def varintLen(v:Long):Int=putVarint(v).length
  final case class NextResult(value:Long,nextPos:Int)
  def nextI64(bytes:Array[Byte],pos:Int):NextResult =
    var z=0L; var shift=0; var p=pos; var done=false; var result=0L
    while !done do
      if p>=bytes.length then throw new IllegalArgumentException("truncated varint stream")
      val b=bytes(p)&0xff; p+=1
      if shift>=64 then throw new IllegalArgumentException("varint too long")
      z|=((b&0x7f).toLong)<<shift
      if (b&0x80)==0 then { result=(z>>>1)^ -(z&1); done=true }
      shift+=7
    NextResult(result,p)
  private def splitmix(x:Long):Long =
    var z=x+0x9e3779b97f4a7c15L
    z=(z^(z>>>30))*0xbf58476d1ce4e5b9L
    z=(z^(z>>>27))*0x94d049bb133111ebL
    z^(z>>>31)
  def pageKey(plo:Long,phi:Long,toks:Array[Int],elo:Long,ehi:Long):Array[Long] =
    var lo=splitmix(plo^0xa24baed4963ee407L); var hi=splitmix(phi^0x9fb21c651e98df25L)
    lo=splitmix(lo^elo); hi=splitmix(hi^ehi)
    lo=splitmix(lo^toks.length.toLong); hi=splitmix(hi^toks.length.toLong*0x9e3779b97f4a7c15L)
    for t<-toks do { lo=splitmix(lo^(t&0xffffffffL)); hi=splitmix(hi^t.toLong) }
    if lo==0&&hi==0 then lo=1
    Array(lo,hi)
  def chain(toks:Array[Int],pageSize:Int,elo:Long,ehi:Long):Array[Long] =
    if pageSize<=0 then Array.emptyLongArray
    else
      val pages=toks.length/pageSize; val o=new Array[Long](pages*2); var plo=0L; var phi=0L; var p=0
      while p<pages do
        val page=toks.slice(p*pageSize,(p+1)*pageSize); val k=pageKey(plo,phi,page,elo,ehi)
        o(p*2)=k(0); o(p*2+1)=k(1); plo=k(0); phi=k(1); p+=1
      o
  def recordVersion:Int=5
  def recordMinVersion:Int=4
  // kv pool sizing (kv/pool.rs pure math)
  def pageBytes(hidden:Int,heads:Int,headDim:Int,layers:Int,bytesPerElem:Int):Long =
    try math.multiplyExact(math.multiplyExact(hidden.toLong,heads)*headDim,bytesPerElem)*2*layers catch case _:ArithmeticException=> throw new IllegalArgumentException("kv page size overflow")
