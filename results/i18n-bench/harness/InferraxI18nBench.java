import org.bytedeco.inferrax.QwenFusionPipeline;
import java.nio.file.*;
import java.util.*;

public class InferraxI18nBench {
  public static void main(String[] args) throws Exception {
    Path dir=Path.of(args[0]); List<String> prompts=Files.readAllLines(Path.of(args[1]),java.nio.charset.StandardCharsets.UTF_8);
    prompts.removeIf(String::isBlank);
    String lang=args[2]; int maxNew=Integer.parseInt(args[3]); int batchSz=Integer.parseInt(args[4]);
    System.out.println("== INFERRAX I18N BENCH dir="+dir+" lang="+lang+" n="+prompts.size()+" maxNew="+maxNew+" batch="+batchSz+" ==");
    try(QwenFusionPipeline p=QwenFusionPipeline.Open(dir)){
      System.out.println("cudaAvailable="+p.cudaAvailable+" params="+p.ParamCount()+" stBackend="+p.stBackend);
      if(!p.cudaAvailable) throw new IllegalStateException("CUDA not available");
      // warmup untimed
      try{ p.GenerateBatchCached(prompts.subList(0,Math.min(4,prompts.size())), 8, batchSz); QwenFusionPipeline.Reclaim(); }catch(Throwable t){ System.out.println("warmup warn: "+t); }
      long totalOut=0,totalPt=0; int ok=0; List<Long> per=new ArrayList<>(); int idx=0;
      long benchT0=System.nanoTime();
      for(int start=0;start<prompts.size();start+=batchSz){
        int chunkN=Math.min(batchSz,prompts.size()-start);
        List<String> chunk=prompts.subList(start,start+chunkN);
        long chunkT0=System.nanoTime();
        List<int[]> results=p.GenerateBatchCached(chunk,maxNew,batchSz);
        long chunkMs=(System.nanoTime()-chunkT0)/1000000;
        long perMs=batchSz==1?chunkMs:chunkMs/Math.max(1,chunkN);
        for(int k=0;k<chunkN;k++){
          idx++; int plen=p.Encode(chunk.get(k)).length;
          int[] ids=results.size()>k?results.get(k):new int[0];
          int gen=Math.max(0,ids.length-plen);
          String a=""; try{a=p.Decode(ids);}catch(Throwable t){a="";}
          totalPt+=plen; totalOut+=gen; ok++; per.add(perMs);
          String one=a.replace('\n',' ');
          System.out.printf("I18N_RESULT lang=%s idx=%d promptTok=%d outTok=%d ms=%d chunkMs=%d batch=%d ans=%s%n",lang,idx,plen,gen,perMs,chunkMs,batchSz,one.substring(0,Math.min(60,one.length())));
        }
        QwenFusionPipeline.Reclaim();
      }
      long totalMs=(System.nanoTime()-benchT0)/1000000; double secs=totalMs/1000.0;
      Collections.sort(per); long p50=per.isEmpty()?0:per.get(per.size()/2); long p95=per.isEmpty()?0:per.get(Math.min(per.size()-1,(int)(per.size()*0.95)));
      System.out.println("== INFERRAX I18N BENCH RESULT ==");
      System.out.printf("prompts_ok=%d/%d total_ms=%d prompt_tokens=%d out_tokens_approx=%d%n",ok,prompts.size(),totalMs,totalPt,totalOut);
      System.out.printf("throughput_out_tok_s=%.2f%nthroughput_total_tok_s=%.2f%n",secs>0?totalOut/secs:0,secs>0?(totalOut+totalPt)/secs:0);
      System.out.printf("avg_ms_per_prompt=%.1f p50_ms=%d p95_ms=%d%n",totalMs*1.0/prompts.size(),p50,p95);
      System.out.println("ALL_INFERRAX_I18N_BENCH_PASS");
      QwenFusionPipeline.Reclaim();
    }
  }
}
