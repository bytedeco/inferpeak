package org.bytedeco.inferpeak

/** Replica of quant.rs ActQuantMode + QuantDispatch policy names. */
enum ActQuantMode(val ord:Int,val label:String):
  case Off extends ActQuantMode(0,"off")
  case Auto extends ActQuantMode(1,"auto")
  case Int8 extends ActQuantMode(2,"int8")
  case Fp8 extends ActQuantMode(3,"fp8")
  case MxFp4 extends ActQuantMode(4,"mxfp4")
  override def toString:String=label
object ActQuantMode:
  def fromOrd(o:Int):ActQuantMode=values.find(_.ord==o).getOrElse(throw new IllegalArgumentException(s"unknown ActQuantMode $o"))
  def parse(s:String):ActQuantMode = s.trim.toLowerCase(java.util.Locale.ROOT) match
    case "off"|"none"|"fp16"|"a16"|"disabled" => Off
    case "auto" => Auto
    case "int8"|"i8"|"w8a8"|"w4a8"|"a8" => Int8
    case "fp8"|"mxfp8"|"nvfp8" => Fp8
    case "mxfp4"|"fp4"|"w4a4"|"a4" => MxFp4
    case other => throw new IllegalArgumentException(s"unknown --act-quant mode '$other' (expected off, auto, int8, fp8, mxfp4)")

enum QuantDispatch(val ord:Int,val label:String):
  case Auto extends QuantDispatch(0,"auto")
  case Simt extends QuantDispatch(1,"simt")
  case Nax extends QuantDispatch(2,"nax")
object QuantDispatch:
  def fromOrd(o:Int):QuantDispatch=values.find(_.ord==o).getOrElse(throw new IllegalArgumentException(s"unknown QuantDispatch $o"))
