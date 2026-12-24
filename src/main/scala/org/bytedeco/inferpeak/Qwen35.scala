package org.bytedeco.inferpeak

/** Replica of qwen35.rs norm-offset detection: RMSNorm weights may be
  * stored as [g,1,n] (offset +1) or [g,n,1] (offset 0); mixed is invalid. */
object Qwen35:
  def normOffset(shapes:Array[Array[Int]]):Float =
    var offset:Option[Float]=None
    for t<-shapes do
      if t.length!=3 then throw new IllegalArgumentException("shape must have 3 dims")
      val cur:Float = if t(0)>0&&t(1)==1&&t(2)>1 then 1f else if t(0)>0&&t(2)==1&&t(1)>1 then 0f else throw new IllegalArgumentException(s"ambiguous RMSNorm convention for shape ${t.mkString("[",",","]")}")
      if offset.isDefined&&offset.get!=cur then throw new IllegalArgumentException("mixed Qwen RMSNorm conventions")
      offset=Some(cur)
    offset.getOrElse(throw new IllegalArgumentException("cannot determine Qwen RMSNorm convention without a hybrid convolution"))
