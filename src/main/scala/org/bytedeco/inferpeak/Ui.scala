package org.bytedeco.inferpeak
import scala.collection.mutable.ArrayBuffer

/** Replica of ui.rs helpers that are pure string/number logic:
  * ANSI-aware visible length / truncate / fit, clock & byte formatting,
  * tok/s computation, sparkline levels and terminal size. */
object Ui:
  val version = "0.1.0"

  def visibleLen(s: String): Int =
    var len = 0; var i = 0
    while i < s.length do
      val c = s.charAt(i)
      if c == '\u001b' && i + 1 < s.length && s.charAt(i + 1) == '[' then
        i += 2
        var done = false
        while i < s.length && !done do
          val nc = s.charAt(i); i += 1
          if nc >= '@' && nc <= '~' then done = true
      else { len += 1; i += 1 }
    len

  def truncateAnsi(s: String, maxCols: Int): String =
    if visibleLen(s) <= maxCols then s
    else if maxCols <= 0 then ""
    else
      val out = new StringBuilder(); var vis = 0; var has = false; val limit = maxCols - 1; var i = 0
      var stop = false
      while i < s.length && !stop do
        val c = s.charAt(i)
        if c == '\u001b' && i + 1 < s.length && s.charAt(i + 1) == '[' then
          has = true; out.append(c); i += 1
          if i < s.length then { out.append(s.charAt(i)); i += 1 }
          var done = false
          while i < s.length && !done do
            val nc = s.charAt(i); i += 1; out.append(nc)
            if nc >= '@' && nc <= '~' then done = true
        else if vis >= limit then { out.append('\u2026'); stop = true }
        else { out.append(c); vis += 1; i += 1 }
      if has then out.append("\u001b[0m")
      out.toString

  def fitAnsi(s: String, width: Int): String =
    val t = truncateAnsi(s, width); val vis = visibleLen(t)
    if vis < width then t + " " * (width - vis) else t

  def clockHms(secs: Long): String =
    val d = Math.floorMod(secs, 86400L)
    f"${d / 3600}%02d:${(d % 3600) / 60}%02d:${d % 60}%02d"
  def fmtUptime(secs: Long): String =
    val s = math.max(0L, secs)
    f"${s / 3600}%02d:${(s % 3600) / 60}%02d:${s % 60}%02d"
  def fmtBytes(bytes: Long): String =
    if bytes <= 0 then "0 B"
    else
      val gib = bytes / (1024.0 * 1024.0 * 1024.0)
      if gib >= 1.0 then f"$gib%.2f GiB" else f"${bytes / (1024.0 * 1024.0)}%.1f MiB"
  def fmtNum(n: Long): String =
    val s = n.toString; val o = new StringBuilder()
    var i = 0; while i < s.length do { if i > 0 && (s.length - i) % 3 == 0 then o.append(','); o.append(s.charAt(i)); i += 1 }
    o.toString
  def computeTokS(t: Int, elapsedMs: Double, ttftMs: Double, hasTtft: Boolean): Double =
    if t <= 0 || elapsedMs <= 0 then 0.0
    else
      val dm = if hasTtft && t > 1 && elapsedMs > ttftMs then elapsedMs - ttftMs else elapsedMs
      val nn = if hasTtft && t > 1 then t - 1 else t
      nn / math.max(dm / 1000.0, 1e-6)
  def sparklineLevels(samples: Array[Double], maxCols: Int): Array[Int] =
    if maxCols <= 0 then Array.emptyIntArray
    else if samples.length == 0 then Array.fill(math.min(maxCols, 16))(-1)
    else
      val slice = if samples.length > maxCols then java.util.Arrays.copyOfRange(samples, samples.length - maxCols, samples.length) else samples
      var mx = 1e-6; for v <- slice do if java.lang.Double.isFinite(v) then mx = math.max(mx, v)
      slice.map { v =>
        val norm = if java.lang.Double.isFinite(v) && v > 0 then math.max(0.0, math.min(1.0, v / mx)) else 0.0
        math.min(7, math.round(norm * 7).toInt)
      }
  def termSize: (Int, Int) =
    var cols = 116; var rows = 34
    try { val c = System.getenv("COLUMNS").toInt; if c >= 40 then cols = c } catch case _: Throwable => ()
    try { val r = System.getenv("LINES").toInt; if r >= 12 then rows = r } catch case _: Throwable => ()
    (cols, rows)
  def wrap(text: String, width: Int): Array[String] =
    val lines = ArrayBuffer.empty[String]
    for para <- text.split("\n", -1) do
      if visibleLen(para) <= width then lines += para
      else
        var rest = para
        while visibleLen(rest) > width do
          val cut = truncateAnsi(rest, width + 1).stripSuffix("\u2026")
          lines += cut; rest = rest.substring(math.min(rest.length, visibleLen(cut) + (if cut.contains("\u001b") then math.max(0, cut.length - visibleLen(cut)) else 0)))
          if rest.isEmpty then rest = ""
        if rest.nonEmpty then lines += rest
    lines.toArray
