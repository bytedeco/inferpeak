package org.bytedeco.inferpeak
import java.util.concurrent.atomic.{AtomicBoolean,AtomicInteger}

/** Replica of generation.rs helpers: SIGINT bridge flags and arg parsing. */
object Generation:
  private val sigintCount=new AtomicInteger(0)
  private val flag=new AtomicBoolean(false)
  def requestInterrupt():Unit={ sigintCount.incrementAndGet(); flag.set(true) }
  def clearInterrupt():Unit={ sigintCount.set(0); flag.set(false) }
  def sigintCountValue:Int=sigintCount.get()
  def interruptRequested:Boolean=flag.get()
  def positive(name:String,value:String,max:Int):Int =
    try { val n=value.trim.toLong; if n>=1 && n<=max then return n.toInt } catch { case _:Throwable => () }
    throw new IllegalArgumentException(s"$name must be between 1 and $max")
  def isHelpFlag(s:String):Boolean = s=="-h"||s=="--help"
  def tokenizerDir(dir:java.nio.file.Path):java.nio.file.Path=dir
