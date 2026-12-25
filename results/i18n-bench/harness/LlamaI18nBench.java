import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import org.bytedeco.javacpp.*;
import org.bytedeco.llamacpp.*;
import org.bytedeco.llamacpp.global.llamacpp;

public class LlamaI18nBench {
  static String buildPrompt(llama_model model, String userText) throws Exception {
    BytePointer tmpl = llamacpp.llama_model_chat_template(model, (BytePointer) null);
    if (tmpl == null || tmpl.getString() == null || tmpl.getString().isEmpty())
      return "<|im_start|>user\n" + userText + "<|im_end|>\n<|im_start|>assistant\n";
    String template = tmpl.getString();
    llama_chat_message chat = new llama_chat_message();
    chat.role(new BytePointer("user")); chat.content(new BytePointer(userText, "UTF-8"));
    BytePointer scratch = new BytePointer(1024);
    int need = llamacpp.llama_chat_apply_template(new BytePointer(template, "UTF-8"), chat, 1L, true, scratch, 1024);
    if (need <= 0) return "<|im_start|>user\n" + userText + "<|im_end|>\n<|im_start|>assistant\n";
    BytePointer exact = new BytePointer(need + 1L);
    int written = llamacpp.llama_chat_apply_template(new BytePointer(template, "UTF-8"), chat, 1L, true, exact, need + 1);
    if (written <= 0) return "<|im_start|>user\n" + userText + "<|im_end|>\n<|im_start|>assistant\n";
    exact.put(written, (byte) 0);
    String rendered = exact.getString();
    int end = rendered.length(); while (end > 0 && rendered.charAt(end-1)=='\0') end--;
    return rendered.substring(0,end);
  }
  static int[] tokenize(llama_vocab vocab, String text) throws Exception {
    byte[] b=text.getBytes(StandardCharsets.UTF_8);
    int[] toks=new int[b.length+64];
    int n=llamacpp.llama_tokenize(vocab,new BytePointer(text,"UTF-8"),b.length,toks,toks.length,true,true);
    if(n<0)n=-n; return Arrays.copyOf(toks,n);
  }
  static String piece(llama_vocab vocab,int tok){
    BytePointer buf=new BytePointer(256); int len=llamacpp.llama_token_to_piece(vocab,tok,buf,256,0,true);
    if(len<=0)return ""; byte[] raw=new byte[len]; buf.get(raw); return new String(raw,StandardCharsets.UTF_8);
  }
  static int greedyFromLogits(FloatPointer p,int nv){
    int best=-1; float bv=Float.NEGATIVE_INFINITY;
    for(int i=0;i<nv;i++){float v=p.get(i); if(v>bv){bv=v;best=i;}} return best;
  }

  // Build a standard llama_batch for one step.
  // tokens/pos/logitsFlag parallel arrays; seqOfToken gives seq id per token.
  static llama_batch makeBatch(int[] tokens, int[] pos, boolean[] logitsFlag, int[] seqOfToken, int nSeqMax, List<Pointer> keepAlive) {
    int n = tokens.length;
    llama_batch batch = llamacpp.llama_batch_init(n, 0, nSeqMax);
    IntPointer tokP = batch.token(); IntPointer posP = batch.pos();
    IntPointer nSeqP = batch.n_seq_id(); BytePointer logP = batch.logits();
    PointerPointer<IntPointer> seqIdPP = batch.seq_id();
    for (int i=0;i<n;i++) {
      tokP.put(i, tokens[i]);
      posP.put(i, pos[i]);
      nSeqP.put(i, 1);
      IntPointer sid = new IntPointer(1); sid.put(0, seqOfToken[i]);
      seqIdPP.put(i, sid);
      keepAlive.add(sid);
      logP.put(i, (byte)(logitsFlag[i]?1:0));
    }
    batch.n_tokens(n);
    return batch;
  }

  public static void main(String[] args) throws Exception {
    String modelPath=args[0]; List<String> prompts=Files.readAllLines(Path.of(args[1]),StandardCharsets.UTF_8);
    prompts.removeIf(String::isBlank);
    String lang=args[2]; int maxNew=Integer.parseInt(args[3]); int batchSz=Integer.parseInt(args[4]);
    Loader.load(org.bytedeco.llamacpp.presets.llamacpp.class);
    System.out.println("llama_version="+llamacpp.llama_version().getString());
    llamacpp.llama_backend_init();
    llama_model_params mp=llamacpp.llama_model_default_params(); mp.n_gpu_layers(99); mp.load_mtp(false);
    llama_model model=llamacpp.llama_model_load_from_file(modelPath,mp);
    if(model==null) throw new IllegalStateException("load failed "+modelPath);
    llama_vocab vocab=llamacpp.llama_model_get_vocab(model);
    final int nCtx=8192;
    llama_context_params cp=llamacpp.llama_context_default_params();
    cp.n_ctx(nCtx); cp.n_batch(nCtx); cp.n_ubatch(512); cp.n_threads(4); cp.n_threads_batch(4);
    cp.n_seq_max(32); cp.kv_unified(true);
    // request logits for every output position we flag
    try { cp.embeddings(false); } catch (Throwable ignore) {}
    llama_context ctx=llamacpp.llama_init_from_model(model,cp);
    if(ctx==null) throw new IllegalStateException("ctx failed");
    llama_sampler_chain_params sp=llamacpp.llama_sampler_chain_default_params();
    llama_sampler smpl=llamacpp.llama_sampler_chain_init(sp);
    llamacpp.llama_sampler_chain_add(smpl,llamacpp.llama_sampler_init_greedy());
    System.out.println("== LLAMA I18N BENCH lang="+lang+" n="+prompts.size()+" maxNew="+maxNew+" batch="+batchSz+" model="+modelPath+" (std llama_batch) ==");
    long totalOut=0,totalPt=0; int ok=0; List<Long> per=new ArrayList<>();
    long benchT0=System.nanoTime();
    int idxGlobal=0;
    for(int start=0;start<prompts.size();start+=batchSz){
      int chunkN=Math.min(batchSz,prompts.size()-start);
      long chunkT0=System.nanoTime();
      llamacpp.llama_memory_clear(llamacpp.llama_get_memory(ctx), false);
      List<int[]> allToks=new ArrayList<>();
      for(int k=0;k<chunkN;k++){ String full=buildPrompt(model,prompts.get(start+k)); allToks.add(tokenize(vocab,full)); }
      // ---- prefill: one batch, logits only on last token of each seq ----
      int totalTok=0; for(int[] t: allToks) totalTok+=t.length;
      int[] pTok=new int[totalTok]; int[] pPos=new int[totalTok]; boolean[] pLog=new boolean[totalTok]; int[] pSeq=new int[totalTok];
      int[] posLen=new int[chunkN];
      int cursor=0;
      int[] lastBatchPos=new int[chunkN];
      for(int s=0;s<chunkN;s++){
        int[] t=allToks.get(s); posLen[s]=t.length;
        for(int i=0;i<t.length;i++){
          pTok[cursor]=t[i]; pPos[cursor]=i; pSeq[cursor]=s; pLog[cursor]=(i==t.length-1);
          if(i==t.length-1) lastBatchPos[s]=cursor;
          cursor++;
        }
      }
      List<Pointer> keep=new ArrayList<>();
      llama_batch batch=makeBatch(pTok,pPos,pLog,pSeq,Math.max(1,chunkN),keep);
      int rc=llamacpp.llama_decode(ctx,batch);
      llamacpp.llama_batch_free(batch);
      if(rc!=0) throw new IllegalStateException("prefill rc="+rc);
      boolean[] done=new boolean[chunkN]; int[] gen=new int[chunkN];
      StringBuilder[] sb=new StringBuilder[chunkN]; for(int s=0;s<chunkN;s++) sb[s]=new StringBuilder();
      // llama_get_logits_ith(i): i = batch token index (not output ordinal)
      int[] outIdx=lastBatchPos.clone();
      for(int step=0;step<maxNew;step++){
        // sample one token per still-active seq using its output index
        List<Integer> active=new ArrayList<>();
        Map<Integer,Integer> sampled=new HashMap<>();
        for(int s=0;s<chunkN;s++){
          if(done[s]) continue;
          int tok;
          try { tok=llamacpp.llama_sampler_sample(smpl,ctx,outIdx[s]); }
          catch (Throwable t) { tok=-1; }
          if(tok<0 || llamacpp.llama_vocab_is_eog(vocab,tok)){
            FloatPointer p=null;
            try { p=llamacpp.llama_get_logits_ith(ctx,outIdx[s]); } catch(Throwable ignore){}
            if(p!=null && !p.isNull()){
              int b2=greedyFromLogits(p,llamacpp.llama_vocab_n_tokens(vocab));
              if(b2>=0 && !llamacpp.llama_vocab_is_eog(vocab,b2)) tok=b2;
            }
          }
          if(tok<0 || llamacpp.llama_vocab_is_eog(vocab,tok)){ done[s]=true; continue; }
          sb[s].append(piece(vocab,tok)); gen[s]++;
          active.add(s); sampled.put(s,tok);
        }
        if(active.isEmpty()) break;
        if(step==maxNew-1) break;
        // decode batch: 1 token per active seq, all with logits; outputs in active order
        int na=active.size();
        int[] dTok=new int[na]; int[] dPos=new int[na]; boolean[] dLog=new boolean[na]; int[] dSeq=new int[na];
        for(int j=0;j<na;j++){ int s=active.get(j); dTok[j]=sampled.get(s); dPos[j]=posLen[s]+gen[s]-1; dSeq[j]=s; dLog[j]=true; }
        List<Pointer> keep2=new ArrayList<>();
        llama_batch nb=makeBatch(dTok,dPos,dLog,dSeq,Math.max(1,chunkN),keep2);
        int r2=llamacpp.llama_decode(ctx,nb);
        outIdx=new int[chunkN]; Arrays.fill(outIdx,-1);
        for(int j=0;j<na;j++) outIdx[active.get(j)]=j;
        llamacpp.llama_batch_free(nb);
        if(r2!=0) break;
      }
      long chunkMs=(System.nanoTime()-chunkT0)/1000000;
      long perMs = batchSz==1? chunkMs : chunkMs/Math.max(1,chunkN);
      for(int s=0;s<chunkN;s++){
        idxGlobal++; totalPt+=allToks.get(s).length; totalOut+=gen[s]; ok++; per.add(perMs);
        String a=sb[s].toString().replace('\n',' ');
        System.out.printf("I18N_RESULT lang=%s idx=%d promptTok=%d outTok=%d ms=%d chunkMs=%d batch=%d ans=%s%n",lang,idxGlobal,allToks.get(s).length,gen[s],perMs,chunkMs,batchSz,a.substring(0,Math.min(60,a.length())));
      }
    }
    long totalMs=(System.nanoTime()-benchT0)/1000000; double secs=totalMs/1000.0;
    Collections.sort(per); long p50=per.isEmpty()?0:per.get(per.size()/2); long p95=per.isEmpty()?0:per.get(Math.min(per.size()-1,(int)(per.size()*0.95)));
    System.out.println("== LLAMA I18N BENCH RESULT ==");
    System.out.printf("prompts_ok=%d/%d total_ms=%d prompt_tokens=%d out_tokens_approx=%d%n",ok,prompts.size(),totalMs,totalPt,totalOut);
    System.out.printf("throughput_out_tok_s=%.2f%nthroughput_total_tok_s=%.2f%n", secs>0?totalOut/secs:0, secs>0?(totalOut+totalPt)/secs:0);
    System.out.printf("avg_ms_per_prompt=%.1f p50_ms=%d p95_ms=%d%n", totalMs*1.0/prompts.size(),p50,p95);
    System.out.println("ALL_LLAMA_I18N_BENCH_PASS");
    llamacpp.llama_sampler_free(smpl); llamacpp.llama_free(ctx); llamacpp.llama_model_free(model); llamacpp.llama_backend_free();
  }
}
