package org.bytedeco.inferpeak
import scala.math.{max, min}
import java.nio.file.{Files, Path}
import scala.collection.mutable.ArrayBuffer
import org.bytedeco.pytorch.Tensor
import org.bytedeco.pytorch.global.torch

/** Replica of inferrax linear/swiglu.rs + prefill.rs, Tensor-first:
  * fused SwiGLU MLP, outer-slabbed prefill, delta-log accounting. */
object Linear:
  def allFinite(v:Tensor):Boolean=Tensors.isFiniteAll(v)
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
  /** Fused SwiGLU: gate/up projections + silu*up + down projection, all Tensor. */
  def swigluCpu(gate:Tensor,width:Int,hidden:Int,up:Tensor,down:Tensor,outRows:Int,x:Tensor):Tensor =
    if width<=0||hidden<=0||outRows<=0||hidden>4194304||outRows>4194304 then throw new IllegalArgumentException("invalid SwiGLU dimensions")
    if gate.numel()!=width.toLong*hidden||up.numel()!=width.toLong*hidden||down.numel()!=hidden.toLong*outRows then throw new IllegalArgumentException("invalid SwiGLU dimensions")
    if x.numel()!=width then throw new IllegalArgumentException("invalid SwiGLU input")
    val xv=x.reshape(-1L)
    val gw=gate.reshape(hidden.toLong,width.toLong); val uw=up.reshape(hidden.toLong,width.toLong); val dw=down.reshape(outRows.toLong,hidden.toLong)
    val g=gw.mv(xv); gw.close()
    val u=uw.mv(xv); uw.close(); xv.close()
    val sg=torch.silu(g); g.close()
    val h=sg.mul(u); sg.close(); u.close()
    val y=dw.mv(h); dw.close(); h.close(); Codecs.checkFinite(y); y
  def prefillOuterSlabs(total:Long):Array[Long] = HardwareFit.chunkedPrefill(total.toInt, prefillOuterMax)
  def prefillCaptureWindow(tokenCount:Long,capK:Long):Long=if capK>0 then min(tokenCount,2048L) else 0L
  def prefillCaptureSlot(capIds:Array[Int],layer:Int):Int={ var i=0; while i<capIds.length do { if capIds(i)+1==layer then return i; i+=1 }; -1 }
  def prefillGroupPlan(width:Int,hidden:Int,flags:Int,cacheBudget:Long,unique:Long,experts:Long):Array[Long] =
    val w=width.toLong; val h=hidden.toLong; val gu=if (flags&1)!=0 then w*h/8*5 else w*h/16*9; val dn=if (flags&4)!=0 then w*h/16*11 else gu; val bpe=2*gu+dn
    val maxPer=if bpe>0 then max(1L,min(experts,(cacheBudget/4)/bpe)) else experts
    val groups=max(1L,(unique+maxPer-1)/maxPer)
    Array(gu,dn,bpe,maxPer,groups)
