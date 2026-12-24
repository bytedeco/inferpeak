package org.bytedeco.inferpeak
import scala.math.{max, min, abs}
import java.nio.file.{Files,Path}
import scala.collection.mutable.ArrayBuffer

object Linear:
  def allFinite(v:Array[Float]):Boolean=v.forall(x=>java.lang.Float.isFinite(x))
  def memoryStatsJson:String =
    var rss=0L; var peak=0L
    try { val f=Files.readString(Path.of("/proc/self/statm")).trim.split("\\s+"); if f.length>=2 then rss=f(1).toLong*4096 } catch { case _:Exception => }
    try { for line <- Files.readAllLines(Path.of("/proc/self/status")).toArray(new Array[String](0)) do if line.startsWith("VmHWM:") then { peak=line.substring(6).trim.split("\\s+")(0).toLong*1024 } } catch { case _:Exception => }
    if peak==0 then peak=rss
    s"""{"phys_footprint_bytes":$rss,"phys_footprint_peak_bytes":$peak,"rss_peak_bytes":$peak,"metal_allocated_bytes":0}"""
  val prefillMaxSlots=8192; val prefillOuterMax=24576; val maxRoutedRows=16; val maxDepth=48
  def swigluValidate(total:Long):Unit=if total>16777216 then throw new IllegalArgumentException("oversized SwiGLU output")
  def deltaLogBytes(nk:Long,dk:Long,heads:Long,dv:Long,span:Long):Long =
    if !(span>=1&&span<=16) then throw new IllegalArgumentException("invalid Delta verification span")
    span*(3*nk*dk+heads*(2*dv+1))*4
  def deltaRecordFits(budget:Long,used:Long,nk:Long,dk:Long,heads:Long,dv:Long,span:Long):Int = if deltaLogBytes(nk,dk,heads,dv,span)>budget-used then 0 else 1
  def swigluCpu(gate:Array[Float],width:Int,hidden:Int,up:Array[Float],down:Array[Float],outRows:Int,x:Array[Float]):Array[Float] =
    if width<=0||hidden<=0||outRows<=0||hidden>4194304||outRows>4194304 then throw new IllegalArgumentException("invalid SwiGLU dimensions")
    if gate.length!=width*hidden||up.length!=width*hidden||down.length!=hidden*outRows then throw new IllegalArgumentException("invalid SwiGLU dimensions")
    if x.length!=width then throw new IllegalArgumentException("invalid SwiGLU input")
    Codecs.checkFinite(x); Codecs.checkFinite(gate); Codecs.checkFinite(up); Codecs.checkFinite(down)
    val hid=new Array[Float](hidden)
    var i=0; while i<hidden do { var g=0f; var u=0f; var j=0; while j<width do { g+=gate(i*width+j)*x(j); u+=up(i*width+j)*x(j); j+=1 }; hid(i)=(g*Codecs.sigmoid(g))*u; i+=1 }
    val res=new Array[Float](outRows); i=0; while i<outRows do { var s=0f; var j=0; while j<hidden do { s+=down(i*hidden+j)*hid(j); j+=1 }; res(i)=s; i+=1 }
    res
  def prefillOuterSlabs(total:Long):Array[Long] = { val v=ArrayBuffer.empty[Long]; var rem=total; while rem>0 do { val p=min(rem,24576L); v+=p; rem-=p }; v.toArray }
  def prefillCaptureWindow(tokenCount:Long,capK:Long):Long=if capK>0 then min(tokenCount,2048L) else 0L
  def prefillCaptureSlot(capIds:Array[Int],layer:Int):Int={ var i=0; while i<capIds.length do { if capIds(i)+1==layer then return i; i+=1 }; -1 }
  def prefillGroupPlan(width:Int,hidden:Int,flags:Int,cacheBudget:Long,unique:Long,experts:Long):Array[Long] =
    val w=width.toLong; val h=hidden.toLong; val gu=if (flags&1)!=0 then w*h/8*5 else w*h/16*9; val dn=if (flags&4)!=0 then w*h/16*11 else gu; val bpe=2*gu+dn
    val maxPer=if bpe>0 then max(1L,min(experts,(cacheBudget/4)/bpe)) else experts
    val groups=max(1L,(unique+maxPer-1)/maxPer)
    Array(gu,dn,bpe,maxPer,groups)
