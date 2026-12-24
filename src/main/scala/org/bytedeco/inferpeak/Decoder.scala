package org.bytedeco.inferpeak
import org.bytedeco.pytorch.Tensor

/** Stateful single-sequence decoder (decoder.rs): model dispatch by
  * text model_type, context-limit resolution, greedy/verify stepping.
  * Tensor-first: hidden states and logits are `Tensor`; only token ids
  * cross the host boundary. */
trait StepModel:
  def contextLimit:Int
  def prefillHidden(tokens:Array[Int]):Tensor
  def snapshotPos:Option[Long]=None

enum PromptSnapshotKind:
  case Mistral5, Qwen4, Qwen35

final case class PromptSnap(kind:PromptSnapshotKind,pos:Long,state:Tensor)

final class Decoder(val checkpoint:Checkpoint,maxModelLen:Option[Int],val model:StepModel):
  private var posState:Option[Long]=Some(0L)
  private var mm:Option[PromptMultimodal]=None
  val vocab:Int =
    val v=checkpoint.textConfig.opt("vocab_size")
    v match
      case n:Number if n.longValue()>=1&&n.longValue()<=4194304 => n.intValue()
      case _ => throw new IllegalArgumentException("invalid vocab_size")
  val limit:Int =
    val cfg=checkpoint.textConfig
    val modelMax=cfg.opt("max_position_embeddings") match
      case n:Number if n.longValue()>0 => n.longValue()
      case _ => Long.MaxValue
    maxModelLen match
      case Some(r) =>
        if r==0||r>modelMax then throw new IllegalArgumentException(s"max_model_len $r must be between 1 and $modelMax")
        r
      case None => math.min(modelMax,model.contextLimit.toLong).min(Int.MaxValue.toLong).toInt
  def setMultimodal(m:Option[PromptMultimodal]):Unit={ mm=m.filter(x=> !x.isEmpty) }
  def multimodal:Option[PromptMultimodal]=mm
  def contextLimit:Int=limit
  def position:Option[Long]=posState
  def headName:String="lm_head"
  def step(token:Int):Tensor=prefill(Array(token))
  def prefill(tokens:Array[Int]):Tensor =
    if tokens.isEmpty then throw new IllegalArgumentException("prefill tokens empty")
    val end=posState.getOrElse(throw new IllegalStateException("decoder invalid"))+tokens.length
    if end>limit then throw new IllegalArgumentException(s"context limit $limit exceeded at $end")
    val hidden=model.prefillHidden(tokens)
    val logits=checkpoint.linear(headName,hidden); hidden.close()
    posState=Some(end); logits
  def greedy(tokens:Array[Int]):Int =
    val logits=prefill(tokens); try Decoder.greedyToken(logits) finally logits.close()
  def advance(tokens:Array[Int]):Int=greedy(tokens)
  def verifyGreedy(pending:Int,drafts:Array[Int]):Array[Int] =
    val out=scala.collection.mutable.ArrayBuffer.empty[Int]
    var cur=pending
    var i=0; var stopped=false
    while i<drafts.length&& !stopped do
      val logits=step(cur); val g=try Decoder.greedyToken(logits) finally logits.close()
      if g==drafts(i) then { out+=g; cur=g } else { out+=g; stopped=true }
      i+=1
    if !stopped then { val logits=step(cur); try out+=Decoder.greedyToken(logits) finally logits.close() }
    out.toArray

object Decoder:
  def greedyToken(logits:Tensor):Int = Codecs.greedyToken(logits)
  def verifyPrefixLen(predicted:Array[Int],drafts:Array[Int]):Int =
    var i=0; val n=math.min(predicted.length,drafts.length)
    while i<n&&predicted(i)==drafts(i) do i+=1
    i
  def modelKind(ck:Checkpoint):String = ck.textConfig.optString("model_type","")
  val supportedKinds:Set[String] = Set("qwen3_5_text","qwen3_5_moe_text","qwen3_5","qwen3_5_moe","qwen3_next","qwen4_moe_text","mistral_large5","qwen3","qwen3_moe")
  def requireSupported(ck:Checkpoint):String = {
    val k=modelKind(ck)
    if (!supportedKinds.contains(k)) throw new IllegalArgumentException(s"unsupported text model_type: $k")
    k
  }
  def create(ck:Checkpoint,maxModelLen:Option[Int],model:StepModel):Decoder = new Decoder(ck,maxModelLen,model)
