package org.bytedeco.inferpeak
import scala.collection.mutable.HashMap
import org.bytedeco.pytorch.{Scalar, Tensor}
import org.bytedeco.pytorch.global.torch
import org.json.JSONObject
import java.nio.file.{Files,Path}
import java.nio.charset.StandardCharsets

/** Replica of prism.rs signed Hadamard (inferrax essence: fused
  * sign+Hadamard rotation used to whiten/outlier-suppress activations),
  * Tensor-first butterfly. forward: x*=signs; H; x*=scale
  * inverse: H; x*=scale; x*=signs */
object Prism:
  def blockValid(b:Int):Boolean = b==512||b==1024||b==2048||b==4096
  def signedHadamard(xIn:Tensor,signsIn:Tensor,block:Int,inverse:Boolean):Tensor =
    if block<=0||xIn==null||xIn.numel()==0||xIn.numel()%block!=0 then throw new IllegalArgumentException("invalid Hadamard block")
    if signsIn==null||signsIn.numel()<xIn.numel() then throw new IllegalArgumentException("Hadamard signs shorter than input")
    Codecs.checkFinite(xIn); Codecs.checkFinite(signsIn)
    val nBlocks=xIn.numel()/block
    var v=xIn.reshape(nBlocks.toLong,block.toLong).clone()
    val signs=signsIn.reshape(nBlocks.toLong,block.toLong)
    try
      if !inverse then { val p=v.mul(signs); v.close(); v=p }
      var stride=1
      while stride<block do
        val groups=block/(2*stride)
        val viewed=v.reshape(nBlocks.toLong,groups.toLong,2L,stride.toLong)
        val a=viewed.select(2L,0L); val b=viewed.select(2L,1L)
        val sum=a.add(b); val diff=a.sub(b); a.close(); b.close(); viewed.close()
        val stacked=Tensors.cat(Seq(sum.reshape(nBlocks.toLong,groups.toLong,1L,stride.toLong),diff.reshape(nBlocks.toLong,groups.toLong,1L,stride.toLong)),2L)
        sum.close(); diff.close()
        val nv=stacked.reshape(nBlocks.toLong,block.toLong); stacked.close(); v.close(); v=nv
        stride*=2
      val scale=1.0/math.sqrt(block.toDouble)
      val scaled=v.mul(new Scalar(scale)); v.close(); v=scaled
      if inverse then { val p=v.mul(signs); v.close(); v=p }
      val r=v.reshape(-1L); v.close(); r
    catch { case e:Throwable => v.close(); signs.close(); throw e }
    finally signs.close()

final case class PrismTransform(width:Int,inverse:Boolean)
class Prism(val block:Int,val signs:HashMap[Int,Tensor],val transforms:HashMap[String,PrismTransform]):
  def applies(name:String):Boolean = transforms.contains(name)
  def signsFor(width:Int):Option[Tensor] = signs.get(width)
  def input(name:String,x:Tensor):Tensor =
    transforms.get(name) match
      case Some(t) if !t.inverse => Prism.signedHadamard(x,signs(t.width),block,false)
      case _ => x.clone()
  def embedding(name:String,x:Tensor):Tensor =
    transforms.get(name) match
      case Some(t) if t.inverse => Prism.signedHadamard(x,signs(t.width),block,true)
      case _ => x.clone()

object PrismLoader:
  private def expect(o:JSONObject,k:String,v:Any):Unit =
    if !o.has(k)||o.isNull(k)||String.valueOf(o.get(k))!=String.valueOf(v) then throw new IllegalArgumentException(s"expected $k=$v got ${o.opt(k)}")
  def load(dir:Path):Prism =
    val cfg=new JSONObject(new String(Files.readAllBytes(dir.resolve("config.json")),StandardCharsets.UTF_8))
    val meta=new JSONObject(new String(Files.readAllBytes(dir.resolve("hadamard.json")),StandardCharsets.UTF_8))
    expect(cfg,"schema_version",2); expect(cfg,"model_type","prism_hadamard_qwen35")
    expect(meta,"prism.hadamard.version",1)
    val block=meta.getInt("prism.hadamard.block_size")
    if !Prism.blockValid(block) then throw new IllegalArgumentException(s"unsupported prism.hadamard.block_size: $block")
    val widthsA=meta.getJSONArray("prism.hadamard.sign_widths"); val signsA=meta.getJSONArray("prism.hadamard.sign_values")
    var values=List.empty[Float]; var i=0; while i<signsA.length() do { values:+=signsA.getDouble(i).toFloat; i+=1 }
    val signs=HashMap.empty[Int,Tensor]
    i=0; while i<widthsA.length() do
      val width=widthsA.getInt(i)
      if width%block!=0||signs.contains(width) then throw new IllegalArgumentException(s"invalid or repeated Hadamard sign width $width")
      if values.length<width then throw new IllegalArgumentException("truncated Hadamard signs")
      val vec=values.take(width).toArray
      for (s,j)<-vec.zipWithIndex do if s != -1f&&s != 1f then throw new IllegalArgumentException(s"invalid Hadamard sign at width $width, lane $j")
      signs(width)=Tensors.tensorOfFloats(vec); values=values.drop(width); i+=1
    if values.nonEmpty then throw new IllegalArgumentException("trailing Hadamard sign values")
    val transforms=HashMap.empty[String,PrismTransform]
    val mods=cfg.optJSONArray("modules")
    if mods!=null then
      val text=cfg.optJSONObject("text_config")
      val hidden=if text!=null then text.optInt("hidden_size",0) else 0
      val inter=if text!=null then text.optInt("intermediate_size",0) else 0
      var m=0; while m<mods.length() do
        val mod=mods.getJSONObject(m); val path=mod.getString("path")
        val name=s"language_model.$path.weight"; val inv=name=="language_model.model.embed_tokens.weight"
        val width=mod.optInt("width",0) match
          case 0 => if path=="model.embed_tokens"||path=="lm_head" then hidden else if path.endsWith("mlp.down_proj") then inter else 0
          case w => w
        if width>0 then transforms(name)=PrismTransform(width,inv)
        m+=1
    new Prism(block,signs,transforms)
