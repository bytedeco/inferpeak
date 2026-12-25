package org.bytedeco.inferpeak

/** JNI entry points into libinferpeak_fused.so (src/main/native/fused_decode.cu).
  * Native methods live on the companion *class* so JNI symbols are
  * Java_org_bytedeco_inferpeak_FusedNative_nativeInit etc. */
final class FusedNative:
  @native def nativeInit(ptrs: Array[Long], L: Int, H: Int, I: Int, NH: Int, NK: Int,
                         D: Int, V: Int, eps: Float, theta: Double, cap: Int, doQuant: Boolean): Int
  @native def nativeStep(token: Int, pos: Int): Int
  @native def nativeStepBare(token: Int, pos: Int): Int
  @native def nativePrefill(ids: Array[Int]): Int
  @native def nativeFree(): Unit
  @native def nativeLastError(): Int
  @native def nativeResizeKV(cap: Int): Int
  @native def nativeImportKV(kPtrs: Array[Long], vPtrs: Array[Long], elemsPerLayer: Int): Int

object FusedNative:
  private val inst = new FusedNative
  @volatile private var state = 0 // 0 unknown, 1 loaded, -1 failed

  def available: Boolean = ensureLoaded()

  private def tryLoad(path: String): Boolean =
    try { System.load(java.nio.file.Path.of(path).toAbsolutePath.toString); true }
    catch case t: Throwable => { System.err.println(s"[fused] load $path failed: $t"); false }

  private def ensureLoaded(): Boolean =
    if state != 0 then state > 0
    else synchronized {
      if state != 0 then state > 0
      else {
        var ok = false
        val prop = sys.props.get("inferpeak.native").filter(_.nonEmpty)
        val candidates = scala.collection.mutable.ArrayBuffer[String]()
        prop.foreach(candidates += _)
        candidates += "target/native/libinferpeak_fused.so"
        candidates += "src/main/resources/native/libinferpeak_fused.so"
        val it = candidates.iterator
        while !ok && it.hasNext do ok = tryLoad(it.next())
        if !ok then
          try
            val in = getClass.getResourceAsStream("/native/libinferpeak_fused.so")
            if in != null then
              val tmp = java.nio.file.Files.createTempFile("inferpeak_fused_", ".so")
              java.nio.file.Files.copy(in, tmp, java.nio.file.StandardCopyOption.REPLACE_EXISTING)
              in.close()
              ok = tryLoad(tmp.toString)
          catch case t: Throwable => System.err.println(s"[fused] resource extract failed: $t")
        state = if ok then 1 else -1
        if ok then println("[fused] libinferpeak_fused.so loaded")
        else println("[fused] native lib unavailable, torch path will be used")
        ok
      }
    }

  def init(ptrs: Array[Long], L: Int, H: Int, I: Int, NH: Int, NK: Int,
           D: Int, V: Int, eps: Float, theta: Double, cap: Int, doQuant: Boolean): Int =
    inst.nativeInit(ptrs, L, H, I, NH, NK, D, V, eps, theta, cap, doQuant)

  def step(token: Int, pos: Int): Int = inst.nativeStep(token, pos)
  def stepBare(token: Int, pos: Int): Int = inst.nativeStepBare(token, pos)
  def prefill(ids: Array[Int]): Int = inst.nativePrefill(ids)
  def free(): Unit = if state > 0 then inst.nativeFree()
  def lastError(): Int = if state > 0 then inst.nativeLastError() else -1
  def resizeKV(cap: Int): Int = inst.nativeResizeKV(cap)
  def importKV(kPtrs: Array[Long], vPtrs: Array[Long], elemsPerLayer: Int): Int = inst.nativeImportKV(kPtrs, vPtrs, elemsPerLayer)
