package org.bytedeco.inferpeak
import scala.collection.mutable.ArrayBuffer
import org.bytedeco.pytorch.Tensor

/** Replica of linear.rs / linear/attention.rs / prefix.rs / prefill.rs /
  * swiglu.rs pure layout math not already in Linear.scala. */
object LinearAttention:
  final case class Layout(cols:Int,bits:Int,group:Int,format:Int,weightStride:Long,paramStride:Long,siluScale:Float,laneTile:Int,quantFmt:Int,tensorScale:Float)
  private def prod(a:Long,b:Long):Long =
    try math.multiplyExact(a,b) catch case _:ArithmeticException=> throw new IllegalArgumentException("tensor dimensions overflow")
  def layoutChecked(cols:Long,rows:Long,format:Int,bytes:Long,bits:Long,group:Long,scalesLen:Long,biasesLen:Long):Layout =
    if cols<=0||rows<=0||cols>0xffffffffL then throw new IllegalArgumentException(s"invalid linear shape [$rows, $cols]")
    val size:Long = format match { case 0=>4; case 1|2=>2; case _=> throw new IllegalArgumentException(s"unsupported linear float dtype format $format") }
    var weightStride=0L; var paramStride=0L
    if bits!=0 then
      if !(bits==2||bits==3||bits==4||bits==5||bits==6||bits==8) then throw new IllegalArgumentException("expected U32 affine weights with 2, 3, 4, 5, 6 or 8 bits")
      val rowBits=prod(cols,bits)
      if rowBits%32!=0||group==0||cols%group!=0 then throw new IllegalArgumentException("affine rows must contain complete U32 words and groups")
      val stride=cols/group*size
      if prod(rows,stride)!=scalesLen||scalesLen!=biasesLen then throw new IllegalArgumentException("affine scale or bias length does not match the groups")
      weightStride=rowBits/8; paramStride=stride
    else { weightStride=prod(cols,size); paramStride=0 }
    if prod(rows,weightStride)!=bytes then throw new IllegalArgumentException(s"weight length does not match [$rows, $cols]")
    Layout(cols.toInt,bits.toInt,group.toInt,format,weightStride,paramStride,0f,0,0,1f)
  final case class AttnShape(heads:Int,nk:Int,dk:Int,dv:Int,conv:Int,gate:Int,rotary:Int,pos:Int,eps:Float,theta:Float)
  final case class QsaShape(blockTopk:Int,nHeads:Int,headDim:Int,compressRatio:Int)
  def stateValidate(s:AttnShape,qsa:QsaShape,w:Tensor):Unit =
    if !(s.heads>=1&&s.heads<=64)||s.nk==0||s.heads%s.nk!=0|| !(s.dk>=1&&s.dk<=256)|| !(s.dv>=1&&s.dv<=256)||s.conv>8||(if s.conv==0 then s.gate>2 else s.gate>1)||s.rotary>s.dk||s.rotary%2!=0||(s.conv==0&&s.dk!=s.dv)||s.pos!=0|| !java.lang.Float.isFinite(s.eps)||s.eps<=0|| !java.lang.Float.isFinite(s.theta)||s.theta<=0 then throw new IllegalArgumentException("invalid resident attention shape")
    if qsa.blockTopk>0 then
      if s.conv!=0||qsa.nHeads==0||qsa.nHeads>16||qsa.headDim==0||qsa.headDim>256||qsa.compressRatio==0||qsa.blockTopk>2048||s.rotary>qsa.headDim then throw new IllegalArgumentException("invalid resident QSA shape")
    val qsaNorms=if s.conv==0&&qsa.blockTopk>0 then 2L*qsa.headDim else 0L
    val expected=if s.conv==0 then 2L*s.dk+qsaNorms else ((2L*s.nk*s.dk+s.heads.toLong*s.dv)*s.conv+2L*s.heads+s.dv)
    if w==null||w.numel()!=expected|| !Tensors.isFiniteAll(w) then throw new IllegalArgumentException("invalid resident attention weights")
  final case class MoeTile(expertId:Int,slotStart:Int,len:Int,pad:Int)
  final case class SlotAssignment(slots:Array[Int],toks:Array[Int],weights:Tensor,tiles:Array[MoeTile],waveCounts:Array[Int],waveLens:Array[Int])
  def prefillAssignSlots(toks:Array[Int],ranks:Array[Int],wts:Array[Float],offsets:Array[Int],topK:Int,totalTokens:Int):SlotAssignment =
    val experts=offsets.length-1
    val slots=Array.fill(math.max(0,totalTokens*topK))(-1)
    val allTiles=ArrayBuffer.empty[MoeTile]; val allTok=ArrayBuffer.empty[Int]; val allWtBits=ArrayBuffer.empty[Int]; val allWt=ArrayBuffer.empty[Float]
    val waveCounts=ArrayBuffer.empty[Int]; val waveLens=ArrayBuffer.empty[Int]
    var curTiles=ArrayBuffer.empty[MoeTile]; var curTok=ArrayBuffer.empty[Int]; var curWt=ArrayBuffer.empty[Float]
    var globalBase=0
    var eid=0; while eid<experts do
      val start=offsets(eid); val end=offsets(eid+1); var cs=start
      while cs<end do
        val ce=math.min(end,cs+64)
        if curTok.size+(ce-cs)>8192 then
          globalBase+=curTok.size; waveCounts+=curTok.size; waveLens+=curTok.size
          allTiles++=curTiles; allTok++=curTok; allWt++=curWt; curTiles=ArrayBuffer.empty; curTok=ArrayBuffer.empty; curWt=ArrayBuffer.empty[Float]
        val slotStart=curTok.size; val len=ce-cs; var idx=cs
        while idx<ce do { val tok=toks(idx); val sl=curTok.size; curTok+=tok; curWt+=wts(idx); slots(tok*topK+ranks(idx))=globalBase+sl; idx+=1 }
        curTiles+=MoeTile(eid,slotStart,len,0); cs=ce
      eid+=1
    if curTiles.nonEmpty then { waveCounts+=curTok.size; waveLens+=curTok.size; allTiles++=curTiles; allTok++=curTok; allWt++=curWt }
    SlotAssignment(slots,allTok.toArray,Tensors.tensorOfFloats(allWt.toArray),allTiles.toArray,waveCounts.toArray,waveLens.toArray)
  // prefix.rs delta log pool accounting
  def deltaLogBytes(nk:Long,dk:Long,heads:Long,dv:Long,span:Long):Long=Linear.deltaLogBytes(nk,dk,heads,dv,span)
  def deltaRecordFits(budget:Long,used:Long,nk:Long,dk:Long,heads:Long,dv:Long,span:Long):Int=Linear.deltaRecordFits(budget,used,nk,dk,heads,dv,span)
