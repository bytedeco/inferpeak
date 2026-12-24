package org.bytedeco.inferpeak

/** Replica of lib.rs surface: Shape, Weights (MoE packed), interrupt flags. */
final case class Shape(width:Int,hidden:Int,experts:Int,topK:Int)
final case class Weights(router:Array[Float],packed:Array[Byte],scales:Array[Float])
object Lib {
  def requestInterrupt():Unit = Generation.requestInterrupt()
  def clearInterrupt():Unit = Generation.clearInterrupt()
  def interruptRequested:Boolean = Generation.interruptRequested
  def shape(width:Int,hidden:Int,experts:Int,topK:Int):Shape = Shape(width,hidden,experts,topK)
}
