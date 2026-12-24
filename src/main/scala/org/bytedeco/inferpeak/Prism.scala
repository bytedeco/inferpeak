package org.bytedeco.inferpeak
import scala.collection.mutable.HashMap
import org.json.JSONObject
import java.nio.file.{Files,Path}
import java.nio.charset.StandardCharsets

/** Replica of prism.rs signed Hadamard: normalized Sylvester-Walsh blocks
  * with explicit per-width sign vectors. forward: x*=signs; H; x*=scale
  * inverse: H; x*=scale; x*=signs (H is its own inverse up to scale). */
object Prism:
  def blockValid(b:Int):Boolean = b==512||b==1024||b==2048||b==4096
  def signedHadamard(xIn:Array[Float],signs:Array[Float],block:Int,inverse:Boolean):Array[Float] =
    if block<=0||xIn.isEmpty||xIn.length%block!=0 then throw new IllegalArgumentException("invalid Hadamard block")
    if signs.length<xIn.length then throw new IllegalArgumentException("Hadamard signs shorter than input")
    val v=xIn.clone(); val scale=(1.0/math.sqrt(block.toDouble)).toFloat
    var off=0
    while off<v.length do
      if !inverse then { var i=0; while i<block do { v(off+i)*=signs(off+i); i+=1 } }
      var stride=1
      while stride<block do
        var bse=off
        while bse<off+block do
          var i=0; while i<stride do { val a=v(bse+i); val b=v(bse+stride+i); v(bse+i)=a+b; v(bse+stride+i)=a-b; i+=1 }
          bse+=stride*2
        stride*=2
      var i=0; while i<block do { v(off+i)*=scale; if inverse then v(off+i)*=signs(off+i); i+=1 }
      off+=block
    v

final case class PrismTransform(width:Int,inverse:Boolean)
class Prism(val block:Int,val signs:HashMap[Int,Array[Float]],val transforms:HashMap[String,PrismTransform]):
  def applies(name:String):Boolean = transforms.contains(name)
  def signsFor(width:Int):Option[Array[Float]] = signs.get(width)
  def input(name:String,x:Array[Float]):Unit =
    transforms.get(name) match
      case Some(t) if !t.inverse => System.arraycopy(Prism.signedHadamard(x,signs(t.width),block,false),0,x,0,x.length)
      case _ => ()
  def embedding(name:String,x:Array[Float]):Unit =
    transforms.get(name) match
      case Some(t) if t.inverse => System.arraycopy(Prism.signedHadamard(x,signs(t.width),block,true),0,x,0,x.length)
      case _ => ()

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
    val signs=HashMap.empty[Int,Array[Float]]
    i=0; while i<widthsA.length() do
      val width=widthsA.getInt(i)
      if width%block!=0||signs.contains(width) then throw new IllegalArgumentException(s"invalid or repeated Hadamard sign width $width")
      if values.length<width then throw new IllegalArgumentException("truncated Hadamard signs")
      val vec=values.take(width).toArray
      for (s,j)<-vec.zipWithIndex do if s != -1f&&s != 1f then throw new IllegalArgumentException(s"invalid Hadamard sign at width $width, lane $j")
      signs(width)=vec; values=values.drop(width); i+=1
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
