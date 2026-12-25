import org.bytedeco.splash.runtime.SplashEngine;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.*;

public class SplashI18nBench {
  public static void main(String[] args) throws Exception {
    String modelPath=args[0]; List<String> prompts=Files.readAllLines(Path.of(args[1]),java.nio.charset.StandardCharsets.UTF_8);
    prompts.removeIf(String::isBlank);
    String lang=args[2]; int maxNew=Integer.parseInt(args[3]); int batchSz=Integer.parseInt(args[4]);
    org.bytedeco.javacpp.Loader.load(org.bytedeco.splash.presets.splash.class);
    System.out.println("== SPLASH I18N BENCH lang="+lang+" n="+prompts.size()+" maxNew="+maxNew+" batch="+batchSz+" model="+modelPath+" ==");
    try (SplashEngine.Model model = SplashEngine.Model.load(modelPath);
         SplashEngine.Cache cache = new SplashEngine.Cache(4096, 512);
         SplashEngine engine = new SplashEngine(model, cache, 4096, maxNew, Math.max(1, Runtime.getRuntime().availableProcessors()/2))) {
      System.out.println("backend="+SplashEngine.backend()+" version="+SplashEngine.version()+" vocab="+model.vocabularySize()+" ctx="+model.contextLength()+" family="+model.family()+" loaded="+model.loaded()+" err="+model.error());
      if(!model.loaded()){ System.out.println("SPLASH_LOAD_FAILED "+model.error()); System.exit(2); }
      long totalOut=0,totalPt=0; int ok=0,fail=0; List<Long> per=new ArrayList<>(); int idx=0;
      long benchT0=System.nanoTime();
      // per-request state keyed by id
      ConcurrentHashMap<Long,AtomicInteger> tokCount=new ConcurrentHashMap<>();
      ConcurrentHashMap<Long,StringBuilder> ansMap=new ConcurrentHashMap<>();
      ConcurrentHashMap<Long,CountDownLatch> doneMap=new ConcurrentHashMap<>();
      engine.onEvent(ev->{
        if(ev.type==SplashEngine.FrameType.TOKENS){
          tokCount.computeIfAbsent(ev.requestId,k->new AtomicInteger()).addAndGet(ev.tokens==null?0:ev.tokens.length);
          ansMap.computeIfAbsent(ev.requestId,k->new StringBuilder()).append(ev.text==null?"":ev.text);
        } else if(ev.type==SplashEngine.FrameType.DONE){
          CountDownLatch l=doneMap.get(ev.requestId); if(l!=null) l.countDown();
        } else if(ev.type==SplashEngine.FrameType.ERROR){
          CountDownLatch l=doneMap.get(ev.requestId); if(l!=null) l.countDown();
        }
      });
      for(int start=0;start<prompts.size();start+=batchSz){
        int chunkN=Math.min(batchSz,prompts.size()-start);
        long chunkT0=System.nanoTime();
        List<Long> ids=new ArrayList<>(); List<Integer> ptoks=new ArrayList<>();
        for(int k=0;k<chunkN;k++){
          String q=prompts.get(start+k);
          String prompt="<|im_start|>user\n"+q+"<|im_end|>\n<|im_start|>assistant\n";
          int[] tokens=model.tokenize(prompt,false);
          long rid=start+k+1L; ids.add(rid); ptoks.add(tokens.length);
          tokCount.put(rid,new AtomicInteger(0)); ansMap.put(rid,new StringBuilder()); doneMap.put(rid,new CountDownLatch(1));
          try{ engine.submit(new SplashEngine.Request().id(rid).prompt(tokens).maxNewTokens(maxNew)); }
          catch(Exception e){ fail++; doneMap.get(rid).countDown(); System.out.println("submit fail rid="+rid+" "+e); }
        }
        // tick until all done (splash is tick-driven in this binding)
        long deadline=System.nanoTime()+120_000_000_000L;
        while(System.nanoTime()<deadline){
          boolean all=true; for(long id:ids){ CountDownLatch l=doneMap.get(id); if(l!=null && l.getCount()>0){all=false;break;} }
          if(all) break; engine.tick();
        }
        long chunkMs=(System.nanoTime()-chunkT0)/1000000;
        long perMs=batchSz==1?chunkMs:chunkMs/Math.max(1,chunkN);
        for(int k=0;k<chunkN;k++){
          idx++; long rid=ids.get(k); int ot=tokCount.getOrDefault(rid,new AtomicInteger(0)).get();
          String a=ansMap.getOrDefault(rid,new StringBuilder()).toString().replace('\n',' ');
          totalPt+=ptoks.get(k); totalOut+=ot; if(ot==0) fail++; else ok++; per.add(perMs);
          System.out.printf("I18N_RESULT lang=%s idx=%d promptTok=%d outTok=%d ms=%d chunkMs=%d batch=%d ans=%s%n",lang,idx,ptoks.get(k),ot,perMs,chunkMs,batchSz,a.substring(0,Math.min(60,a.length())));
        }
      }
      long totalMs=(System.nanoTime()-benchT0)/1000000; double secs=totalMs/1000.0;
      Collections.sort(per); long p50=per.isEmpty()?0:per.get(per.size()/2); long p95=per.isEmpty()?0:per.get(Math.min(per.size()-1,(int)(per.size()*0.95)));
      System.out.println("== SPLASH I18N BENCH RESULT ==");
      System.out.printf("prompts_ok=%d/%d fail=%d total_ms=%d prompt_tokens=%d out_tokens_approx=%d%n",ok,prompts.size(),fail,totalMs,totalPt,totalOut);
      System.out.printf("throughput_out_tok_s=%.2f%nthroughput_total_tok_s=%.2f%n",secs>0?totalOut/secs:0,secs>0?(totalOut+totalPt)/secs:0);
      System.out.printf("avg_ms_per_prompt=%.1f p50_ms=%d p95_ms=%d%n",totalMs*1.0/prompts.size(),p50,p95);
      System.out.println(fail==0?"ALL_SPLASH_I18N_BENCH_PASS":"SPLASH_I18N_BENCH_PARTIAL_FAIL="+fail);
    }
  }
}
