package org.bytedeco.inferpeak

enum QuantFormat(val ord: Int, val wireName: String, val bitsPerWeight: Float, val nominalBits: Int, val colsAlignment: Int, val hasNativeNax: Boolean):
  case FP16 extends QuantFormat(0, "fp16", 16f, 16, 16, true)
  case BF16 extends QuantFormat(1, "bf16", 16f, 16, 16, true)
  case INT8_AFFINE extends QuantFormat(2, "int8-g64", 8.5f, 8, 64, false)
  case INT8_ROW extends QuantFormat(3, "int8-row", 8f, 8, 16, true)
  case MXINT8 extends QuantFormat(4, "mxint8", 8.25f, 8, 32, true)
  case INT4_AFFINE extends QuantFormat(5, "int4-g64", 4.5f, 4, 64, false)
  case MXINT4 extends QuantFormat(6, "mxint4", 4.25f, 4, 32, true)
  case MXFP8 extends QuantFormat(7, "mxfp8", 8.25f, 8, 32, true)
  case MXFP4 extends QuantFormat(8, "mxfp4", 4.25f, 4, 32, true)
  case NVFP8 extends QuantFormat(9, "nvfp8", 8f, 8, 16, true)
  case NVFP4 extends QuantFormat(10, "nvfp4", 4.5f, 4, 32, false)
  case INT4_ROW extends QuantFormat(11, "int4-row", 4f, 4, 32, true)
  override def toString: String = wireName

object QuantFormat:
  def fromOrd(o: Int): QuantFormat =
    values.find(_.ord == o).getOrElse(throw new IllegalArgumentException(s"unknown ordinal $o"))
  def parse(s: String): QuantFormat =
    values.find(_.wireName == s).getOrElse(throw new IllegalArgumentException(s"unknown quant format '$s'"))
