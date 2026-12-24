package org.bytedeco.inferpeak
import java.nio.file.{Files,Path}

/** Replica of server.rs sizing helpers + ServerConfig defaults. */
object ServerInfo:
  def totalMemoryBytes:Long = {
    try {
      val lines = Files.readAllLines(Path.of("/proc/meminfo"))
      var i=0
      while (i<lines.size()) {
        val line = lines.get(i)
        if (line.startsWith("MemTotal:")) return line.trim.split("\\s+")(1).toLong*1024L
        i+=1
      }
    } catch { case _:Throwable => () }
    0L
  }
  def defaultExpertCacheBytes:Long =
    val mem=totalMemoryBytes
    if mem>0 then
      val gib=mem>>30
      if gib>=60 then return 24576L<<20
      if gib>=44 then return 16384L<<20
      if gib>=30 then return 8192L<<20
      val capped=(mem/4)& ~((256L<<20)-1)
      return math.max(2048L<<20,math.min(6144L<<20,capped))
    8192L<<20
  def isBoundary(s:String,i:Int):Boolean = i<=0||i>=s.length|| !Character.isSurrogate(s.charAt(i))
  def suffixPrefixOverlap(hay:String,needle:String):Int =
    val maxLen=math.min(hay.length,math.max(0,needle.length-1)); var best=0; var len=1
    while len<=maxLen do
      val start=hay.length-len
      if isBoundary(hay,start)&&isBoundary(needle,len)&&hay.substring(start)==needle.substring(0,len) then best=len
      len+=1
    best

final case class ServerConfig(
  modelDir:java.nio.file.Path,
  modelName:String="inferrax-model",
  host:String="127.0.0.1",
  port:Int=8080,
  sharedCacheBytes:Long=2048L<<20,
  expertCacheBytes:Long=ServerInfo.defaultExpertCacheBytes,
  maxSequences:Int=8,
  maxModelLen:Option[Int]=None,
  tokenBudget:Int=24576,
  lookahead:Int=0,
  draftDir:Option[java.nio.file.Path]=None,
  draftFormat:QuantFormat=QuantFormat.MXFP4,
  draftClip:Option[Float]=None,
  defaultThinking:String="high",
  prefixCacheEntries:Int=4,
  kvFp16:Boolean=true,
  targetQuant:Option[Int]=None,
  actQuant:ActQuantMode=ActQuantMode.Auto,
  logRequests:Boolean=false
)
object ServerConfig:
  def apply(modelDir:java.nio.file.Path):ServerConfig =
    val name=Option(modelDir.getFileName).map(_.toString).filter(_.nonEmpty).getOrElse("inferrax-model")
    new ServerConfig(modelDir,modelName=name)
