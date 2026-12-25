import static org.bytedeco.gpt4all.c.global.gpt4all_c.*;
import java.nio.file.*;
import java.util.*;
import org.bytedeco.gpt4all.c.*;
import org.bytedeco.javacpp.*;

public class Gpt4AllI18nBench {
  static class State{int pt;int rt;StringBuilder resp=new StringBuilder();}
  public static void main(String[] args) throws Exception {
    String modelPath=args[0]; List<String> prompts=Files.readAllLines(Path.of(args[1]),java.nio.charset.StandardCharsets.UTF_8);
    prompts.removeIf(String::isBlank);
    String lang=args[2]; int maxNew=Integer.parseInt(args[3]); int batchSz=Integer.parseInt(args[4]);
    int nCtx=512;
    Loader.load(org.bytedeco.gpt4all.c.global.gpt4all_c.class);
    String sp=System.getProperty("gpt4all.backends");
    if(sp!=null&&!sp.isEmpty()) llmodel_set_implementation_search_path(new BytePointer(sp));
    System.out.println("== GPT4ALL I18N BENCH lang="+lang+" n="+prompts.size()+" maxNew="+maxNew+" batch="+batchSz+" (sequential grouped; GPT4All llmodel_prompt is single-request blocking) model="+modelPath+" ==");
    llmodel_model handle=null;
    try{
      PointerPointer<BytePointer> error=new PointerPointer<>(1);
      handle=llmodel_model_create2(new BytePointer(modelPath),new BytePointer("auto"),error);
      if(handle==null) throw new IllegalStateException("create failed: "+(error.getString(0)==null?"unknown":error.getString(0)));
      if(!llmodel_gpu_init_gpu_device_by_int(handle,0)) throw new IllegalStateException("CUDA device init failed");
      if(!llmodel_loadModel(handle,modelPath,nCtx,100)) throw new IllegalStateException("load failed");
      BytePointer bn=llmodel_model_backend_name(handle);
      System.out.println("backend="+(bn==null?"null":bn.getString()));
      long totalOut=0,totalPt=0; int ok=0,fail=0; List<Long> per=new ArrayList<>(); int idx=0;
      long benchT0=System.nanoTime();
      for(int start=0;start<prompts.size();start+=batchSz){
        int chunkN=Math.min(batchSz,prompts.size()-start);
        long chunkT0=System.nanoTime();
        List<int[]> counts=new ArrayList<>(); List<String> answers=new ArrayList<>();
        for(int k=0;k<chunkN;k++){
          String q=prompts.get(start+k);
          State st=new State();
          llmodel_prompt_callback pcb=new llmodel_prompt_callback(){ public boolean call(IntPointer ids,int n,boolean cached){st.pt+=n;return true;} };
          llmodel_response_callback rcb=new llmodel_response_callback(){ public boolean call(int tok,BytePointer piece){st.rt++; if(piece!=null&&!piece.isNull()) st.resp.append(piece.getString()); return true;} };
          llmodel_prompt_context ctx=new llmodel_prompt_context();
          ctx.n_predict(maxNew).top_k(40).top_p(0.9f).min_p(0.0f).temp(0.7f).n_batch(32).repeat_penalty(1.05f).repeat_last_n(64).context_erase(0.5f);
          String prompt="<|im_start|>user\n"+q+"<|im_end|>\n<|im_start|>assistant\n";
          PointerPointer<BytePointer> err2=new PointerPointer<>(1);
          boolean okk=false;
          try{ okk=llmodel_prompt(handle,new BytePointer(prompt),pcb,rcb,ctx,err2); }catch(Throwable t){ System.out.println("prompt exception idx="+(start+k+1)+" "+t); }
          if(!okk){ fail++; }
          counts.add(new int[]{st.pt,st.rt}); answers.add(st.resp.toString());
        }
        long chunkMs=(System.nanoTime()-chunkT0)/1000000;
        long perMs=batchSz==1?chunkMs:chunkMs/Math.max(1,chunkN);
        for(int k=0;k<chunkN;k++){
          idx++; totalPt+=counts.get(k)[0]; totalOut+=counts.get(k)[1]; if(counts.get(k)[1]>0) ok++; else fail++; per.add(perMs);
          String a=answers.get(k).replace('\n',' ');
          System.out.printf("I18N_RESULT lang=%s idx=%d promptTok=%d outTok=%d ms=%d chunkMs=%d batch=%d ans=%s%n",lang,idx,counts.get(k)[0],counts.get(k)[1],perMs,chunkMs,batchSz,a.substring(0,Math.min(60,a.length())));
        }
      }
      long totalMs=(System.nanoTime()-benchT0)/1000000; double secs=totalMs/1000.0;
      Collections.sort(per); long p50=per.isEmpty()?0:per.get(per.size()/2); long p95=per.isEmpty()?0:per.get(Math.min(per.size()-1,(int)(per.size()*0.95)));
      System.out.println("== GPT4ALL I18N BENCH RESULT ==");
      System.out.printf("prompts_ok=%d/%d fail=%d total_ms=%d prompt_tokens=%d out_tokens_approx=%d%n",ok,prompts.size(),fail,totalMs,totalPt,totalOut);
      System.out.printf("throughput_out_tok_s=%.2f%nthroughput_total_tok_s=%.2f%n",secs>0?totalOut/secs:0,secs>0?(totalOut+totalPt)/secs:0);
      System.out.printf("avg_ms_per_prompt=%.1f p50_ms=%d p95_ms=%d%n",totalMs*1.0/prompts.size(),p50,p95);
      System.out.println(fail==0?"ALL_GPT4ALL_I18N_BENCH_PASS":"GPT4ALL_I18N_BENCH_PARTIAL_FAIL="+fail);
    } finally { if(handle!=null) llmodel_model_destroy(handle); }
  }
}
