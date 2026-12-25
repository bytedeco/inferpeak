// inferpeak fused single-stream decode engine (CUDA).
// Essence from inferrax/strata/TensorRT-LLM/splash (LM Studio):
//  * ONE JNI call per token: all 28 layers run in C++ (no per-op JNI dispatch).
//  * INT8 per-row GEMV for decode (bandwidth-bound): half the bytes of BF16.
//  * Fused QKV GEMV, fused gate/up GEMV, fused RMSNorm, fused QK-norm+RoPE
//    writing a K-major KV cache, online-softmax attention, fused SwiGLU,
//    INT8 lm_head GEMV + on-GPU argmax (token never leaves the device).
#include <jni.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <cmath>

#define CK(x) do{ cudaError_t _e=(x); if(_e!=cudaSuccess) fprintf(stderr,"[fused] %s @%d: %s\n",#x,__LINE__,cudaGetErrorString(_e)); }while(0)
__device__ __forceinline__ float bf2f(uint16_t b){ uint32_t u=((uint32_t)b)<<16; return *(float*)&u; }
__device__ __forceinline__ uint16_t f2bf(float f){ uint32_t u=*(uint32_t*)&f; u += 0x7fffu + ((u>>16)&1u); return (uint16_t)(u>>16); }

// ---------- quantize bf16 [rows,cols] -> int8 + per-row scales ----------
__global__ void quantRowKernel(const uint16_t* __restrict__ W, int8_t* __restrict__ Q,
                               float* __restrict__ S, int rows, int cols){
  __shared__ float red[256];
  int row=blockIdx.x, tid=threadIdx.x;
  const uint16_t* Wr=W+(size_t)row*cols;
  float amax=0.f;
  for(int k=tid;k<cols;k+=256){ float a=fabsf(bf2f(Wr[k])); amax=fmaxf(amax,a); }
  red[tid]=amax; __syncthreads();
  for(int o=128;o>0;o>>=1){ if(tid<o) red[tid]=fmaxf(red[tid],red[tid+o]); __syncthreads(); }
  float scale = red[0]>0.f ? red[0]/127.f : 1.f;
  if(tid==0) S[row]=scale;
  float inv=1.f/scale;
  int8_t* Qr=Q+(size_t)row*cols;
  for(int k=tid;k<cols;k+=256){
    int q=(int)lrintf(bf2f(Wr[k])*inv);
    q=max(-127,min(127,q));
    Qr[k]=(int8_t)q;
  }
}

__global__ void embedCopy(const uint16_t* __restrict__ embed,const int* __restrict__ tokPtr,uint16_t* __restrict__ x,int H){
  int tok=*tokPtr; const uint16_t* row=embed+(size_t)tok*H;
  for(int i=threadIdx.x;i<H;i+=blockDim.x) x[i]=row[i];
}
// ---------- RMSNorm: x bf16 -> out fp32 ----------
__global__ void rmsAdd1(uint16_t* __restrict__ x, const uint16_t* __restrict__ y,
                        const uint16_t* __restrict__ w, float* __restrict__ out, int n, float eps){ // writes x+=y back (residual stream must persist)
  __shared__ float red[512];
  int tid=threadIdx.x;
  float ss=0.f;
  for(int i=tid;i<n;i+=blockDim.x){ float v=bf2f(x[i])+bf2f(y[i]); ss+=v*v; }
  red[tid]=ss; __syncthreads();
  for(int o=256;o>0;o>>=1){ if(tid<o) red[tid]+=red[tid+o]; __syncthreads(); }
  float r=rsqrtf(red[0]/(float)n+eps);
  for(int i=tid;i<n;i+=blockDim.x){ float v=bf2f(x[i])+bf2f(y[i]); x[i]=f2bf(v); out[i]=v*r*bf2f(w[i]); }
}
__global__ void rmsNorm1(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                         float* __restrict__ out, int n, float eps){
  __shared__ float red[512];
  int tid=threadIdx.x;
  float ss=0.f;
  for(int i=tid;i<n;i+=blockDim.x){ float v=bf2f(x[i]); ss+=v*v; }
  red[tid]=ss; __syncthreads();
  for(int o=256;o>0;o>>=1){ if(tid<o) red[tid]+=red[tid+o]; __syncthreads(); }
  float r=rsqrtf(red[0]/(float)n+eps);
  for(int i=tid;i<n;i+=blockDim.x) out[i]=bf2f(x[i])*r*bf2f(w[i]);
}

// ---------- GEMV core: warp per row, x in shared (fp32) ----------
__device__ __forceinline__ float gemvRowInt8(const float* xs, const int8_t* W8, float s, int cols, int lane){
  float acc=0.f;
  if((cols & 127)==0){
    const int4* W4=(const int4*)W8; int n4=cols>>4; // int4 = 16 int8 lanes-group
    for(int i=lane;i<n4;i+=32){
      int4 v=W4[i];
      uint32_t w0=(uint32_t)v.x,w1=(uint32_t)v.y,w2=(uint32_t)v.z,w3=(uint32_t)v.w;
      int b=16*i; // int4 = 16 int8 elements
      acc+=xs[b]*(float)(int8_t)w0+xs[b+1]*(float)(int8_t)(w0>>8)+xs[b+2]*(float)(int8_t)(w0>>16)+xs[b+3]*(float)(int8_t)(w0>>24)
          +xs[b+4]*(float)(int8_t)w1+xs[b+5]*(float)(int8_t)(w1>>8)+xs[b+6]*(float)(int8_t)(w1>>16)+xs[b+7]*(float)(int8_t)(w1>>24)
          +xs[b+8]*(float)(int8_t)w2+xs[b+9]*(float)(int8_t)(w2>>8)+xs[b+10]*(float)(int8_t)(w2>>16)+xs[b+11]*(float)(int8_t)(w2>>24)
          +xs[b+12]*(float)(int8_t)w3+xs[b+13]*(float)(int8_t)(w3>>8)+xs[b+14]*(float)(int8_t)(w3>>16)+xs[b+15]*(float)(int8_t)(w3>>24);
    }
  }else
  for(int k=lane;k<cols;k+=32) acc+=xs[k]*(float)W8[k];
  #pragma unroll
  for(int o=16;o>0;o>>=1) acc+=__shfl_down_sync(0xffffffffu,acc,o);
  return acc*s;
}
__device__ __forceinline__ float gemvRowBf(const float* xs, const uint16_t* W16, int cols, int lane){
  float acc=0.f;
  if((cols & 255)==0){
    const uint4* Wv=(const uint4*)W16; int n8=cols>>3;
    for(int i=lane;i<n8;i+=32){
      uint4 v=Wv[i];
      uint32_t ww[4]={(uint32_t)v.x,(uint32_t)v.y,(uint32_t)v.z,(uint32_t)v.w};
      #pragma unroll
      for(int j=0;j<4;j++) acc+=xs[8*i+2*j]*bf2f((uint16_t)ww[j])+xs[8*i+2*j+1]*bf2f((uint16_t)(ww[j]>>16));
    }
  }else
  for(int k=lane;k<cols;k+=32) acc+=xs[k]*bf2f(W16[k]);
  #pragma unroll
  for(int o=16;o>0;o>>=1) acc+=__shfl_down_sync(0xffffffffu,acc,o);
  return acc;
}

// fused QKV (int8-row). WMODE1: bf16 weights, scales unused.
template<int WMODE>
__global__ void gemvQKV(const float* __restrict__ x,
  const void* __restrict__ qw,const void* __restrict__ kw,const void* __restrict__ vw,
  const float* __restrict__ qs,const float* __restrict__ ks,const float* __restrict__ vs,
  uint16_t* __restrict__ qy,uint16_t* __restrict__ ky,uint16_t* __restrict__ vy,
  int qr,int kr,int cols){
  extern __shared__ float xs[];
  int tid=threadIdx.x;
  for(int i=tid;i<cols;i+=blockDim.x) xs[i]=x[i];
  __syncthreads();
  int warp=tid>>5, lane=tid&31;
  int row=(int)blockIdx.x*8+warp;
  if(row>=qr+2*kr) return;
  const void* W; const float* S; uint16_t* Y; int r;
  if(row<qr){ W=qw;S=qs;Y=qy;r=row; }
  else if(row<qr+kr){ W=kw;S=ks;Y=ky;r=row-qr; }
  else { W=vw;S=vs;Y=vy;r=row-qr-kr; }
  float acc = WMODE==1 ? gemvRowBf(xs,(const uint16_t*)W+(size_t)r*cols,cols,lane)
                       : gemvRowInt8(xs,(const int8_t*)W+(size_t)r*cols,S[r],cols,lane);
  if(lane==0) Y[r]=f2bf(acc);
}
// fused gate/up (int8-row)
template<int WMODE>
__global__ void gemvGateUp(const float* __restrict__ x,
  const void* __restrict__ gw,const void* __restrict__ uw,
  const float* __restrict__ gs,const float* __restrict__ us,
  uint16_t* __restrict__ gy,uint16_t* __restrict__ uy,int inter,int cols){
  extern __shared__ float xs[];
  int tid=threadIdx.x;
  for(int i=tid;i<cols;i+=blockDim.x) xs[i]=x[i];
  __syncthreads();
  int warp=tid>>5, lane=tid&31;
  int row=(int)blockIdx.x*8+warp;
  if(row>=2*inter) return;
  const void* W; const float* S; uint16_t* Y; int r;
  if(row<inter){ W=gw;S=gs;Y=gy;r=row; } else { W=uw;S=us;Y=uy;r=row-inter; }
  float acc = WMODE==1 ? gemvRowBf(xs,(const uint16_t*)W+(size_t)r*cols,cols,lane)
                       : gemvRowInt8(xs,(const int8_t*)W+(size_t)r*cols,S[r],cols,lane);
  if(lane==0) Y[r]=f2bf(acc);
}
// single GEMV bf16 out (O / down), int8-row or bf16
template<int WMODE>
__global__ void gemvOne(const float* __restrict__ x, const void* __restrict__ W,
  const float* __restrict__ S, uint16_t* __restrict__ y,int rows,int cols){
  extern __shared__ float xs[];
  int tid=threadIdx.x;
  for(int i=tid;i<cols;i+=blockDim.x) xs[i]=x[i];
  __syncthreads();
  int warp=tid>>5, lane=tid&31;
  int row=(int)blockIdx.x*8+warp;
  if(row>=rows) return;
  float acc = WMODE==1 ? gemvRowBf(xs,(const uint16_t*)W+(size_t)row*cols,cols,lane)
                       : gemvRowInt8(xs,(const int8_t*)W+(size_t)row*cols,S[row],cols,lane);
  if(lane==0) y[row]=f2bf(acc);
}
// lm_head fp32 out
__global__ void gemvF32(const float* __restrict__ x, const int8_t* __restrict__ W,
  const float* __restrict__ S, float* __restrict__ y,int rows,int cols){
  extern __shared__ float xs[];
  int tid=threadIdx.x;
  for(int i=tid;i<cols;i+=blockDim.x) xs[i]=x[i];
  __syncthreads();
  int warp=tid>>5, lane=tid&31;
  int row=(int)blockIdx.x*8+warp;
  if(row>=rows) return;
  float acc=gemvRowInt8(xs,W+(size_t)row*cols,S[row],cols,lane);
  if(lane==0) y[row]=acc;
}

// ---------- fused QK-norm + RoPE(rotate-half), K -> cache ----------
__global__ void qkNormRope(const uint16_t* __restrict__ qsrc,const uint16_t* __restrict__ ksrc,
  const uint16_t* __restrict__ qw,const uint16_t* __restrict__ kw,
  const float* __restrict__ invFreq, float* __restrict__ qOut, uint16_t* __restrict__ kCache,
  const uint16_t* __restrict__ vsrc, uint16_t* __restrict__ vCache,
  int nHeads,int cap,const int* posPtr,int headDim){
  int pos=*posPtr;
  __shared__ float red[128];
  int h=blockIdx.x, tid=threadIdx.x, half=headDim/2;
  bool isQ=h<nHeads;
  int hd=isQ?h:h-nHeads;
  const uint16_t* src=isQ?qsrc+(size_t)h*headDim:ksrc+(size_t)hd*headDim;
  const uint16_t* w=isQ?qw:kw;
  float v=bf2f(src[tid]);
  red[tid]=v*v; __syncthreads();
  for(int o=64;o>0;o>>=1){ if(tid<o) red[tid]+=red[tid+o]; __syncthreads(); }
  float r=rsqrtf(red[0]/(float)headDim+1e-6f);
  int partner=tid<half?tid+half:tid-half;
  float pv=bf2f(src[partner]);
  float n1=v*r*bf2f(w[tid]);
  float n2=pv*r*bf2f(w[partner]);
  float rot=tid<half?-n2:n2;
  float ang=(float)pos*invFreq[tid&63];
  float out=n1*cosf(ang)+rot*sinf(ang);
  if(isQ) qOut[(size_t)h*headDim+tid]=out;
  else { kCache[(((size_t)hd*cap)+pos)*headDim+tid]=f2bf(out);
         vCache[(((size_t)hd*cap)+pos)*headDim+tid]=vsrc[(size_t)hd*headDim+tid]; }
}
__global__ void copyVKernel(const uint16_t* __restrict__ vsrc,uint16_t* __restrict__ vCache,int cap,int pos,int headDim){
  int hd=blockIdx.x, tid=threadIdx.x;
  vCache[(((size_t)hd*cap)+pos)*headDim+tid]=vsrc[(size_t)hd*headDim+tid];
}
// ---------- decode attention, online softmax ----------
__global__ void attnWarp(const float* __restrict__ qF,const uint16_t* __restrict__ kCache,
  const uint16_t* __restrict__ vCache,float* __restrict__ out,
  int group,int cap,const int* posPtr,int headDim,float scale){
  int seqLen=*posPtr+1;
  // block=128 threads (4 warps), grid=NH/4 blocks; warp w -> head hb+w, lane l -> dims l,l+32,l+64,l+96
  int lane=threadIdx.x&31, warp=threadIdx.x>>5;
  int h=(int)blockIdx.x*4+warp, kv=h/group;
  const uint16_t* Kb=kCache+(size_t)kv*cap*headDim;
  const uint16_t* Vb=vCache+(size_t)kv*cap*headDim;
  const float* qh=qF+(size_t)h*headDim;
  float q0=qF[(size_t)h*headDim+lane], q1=qF[(size_t)h*headDim+lane+32], q2=qF[(size_t)h*headDim+lane+64], q3=qF[(size_t)h*headDim+lane+96];
  (void)qh;
  float m=-1e30f,sum=0.f,a0=0.f,a1=0.f,a2=0.f,a3=0.f;
  for(int t=0;t<seqLen;t++){
    const uint16_t* kt=Kb+(size_t)t*headDim;
    float part=q0*bf2f(kt[lane])+q1*bf2f(kt[lane+32])+q2*bf2f(kt[lane+64])+q3*bf2f(kt[lane+96]);
    #pragma unroll
    for(int o=16;o>0;o>>=1) part+=__shfl_down_sync(0xffffffffu,part,o);
    float score=__shfl_sync(0xffffffffu,part,0)*scale;
    float mNew=fmaxf(m,score);
    float corr=expf(m-mNew), e=expf(score-mNew);
    sum=sum*corr+e;
    const uint16_t* vt=Vb+(size_t)t*headDim;
    a0=a0*corr+e*bf2f(vt[lane]); a1=a1*corr+e*bf2f(vt[lane+32]); a2=a2*corr+e*bf2f(vt[lane+64]); a3=a3*corr+e*bf2f(vt[lane+96]);
    m=mNew;
  }
  float inv=1.f/sum;
  out[(size_t)h*headDim+lane]=a0*inv; out[(size_t)h*headDim+lane+32]=a1*inv;
  out[(size_t)h*headDim+lane+64]=a2*inv; out[(size_t)h*headDim+lane+96]=a3*inv;
}
__global__ void attnDecode(const float* __restrict__ qF,const uint16_t* __restrict__ kCache,
  const uint16_t* __restrict__ vCache,float* __restrict__ out,
  int group,int cap,int seqLen,int headDim,float scale){
  __shared__ float qs[128];
  __shared__ float red[128];
  int h=blockIdx.x, tid=threadIdx.x, kv=h/group;
  qs[tid]=qF[(size_t)h*headDim+tid];
  __syncthreads();
  const uint16_t* Kb=kCache+(size_t)kv*cap*headDim;
  const uint16_t* Vb=vCache+(size_t)kv*cap*headDim;
  float m=-1e30f,sum=0.f,acc=0.f;
  for(int t=0;t<seqLen;t++){
    red[tid]=qs[tid]*bf2f(Kb[(size_t)t*headDim+tid]);
    __syncthreads();
    for(int o=64;o>0;o>>=1){ if(tid<o) red[tid]+=red[tid+o]; __syncthreads(); }
    float score=red[0]*scale;
    float mNew=fmaxf(m,score);
    float corr=expf(m-mNew);
    float e=expf(score-mNew);
    sum=sum*corr+e;
    acc=acc*corr+e*bf2f(Vb[(size_t)t*headDim+tid]);
    m=mNew;
    __syncthreads();
  }
  out[(size_t)h*headDim+tid]=acc/sum;
}
__global__ void addInPlace(uint16_t* __restrict__ x,const uint16_t* __restrict__ y,int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n) x[i]=f2bf(bf2f(x[i])+bf2f(y[i]));
}
__global__ void swigluKernel(const uint16_t* __restrict__ g,const uint16_t* __restrict__ u,uint16_t* __restrict__ o,int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n){ float gv=bf2f(g[i]); float sil=gv/(1.f+expf(-gv)); o[i]=f2bf(sil*bf2f(u[i])); }
}
__global__ void swigluFp32(const uint16_t* __restrict__ g,const uint16_t* __restrict__ u,float* __restrict__ o,int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n){ float gv=bf2f(g[i]); float sil=gv/(1.f+expf(-gv)); o[i]=sil*bf2f(u[i]); }
}
__global__ void argmaxKernel(const float* __restrict__ v,int n,int* __restrict__ out){
  __shared__ float vals[1024];
  __shared__ int idxs[1024];
  int tid=threadIdx.x;
  float best=-3.4e38f; int bi=0;
  for(int i=tid;i<n;i+=1024){ float x=v[i]; if(x>best){best=x;bi=i;} }
  vals[tid]=best; idxs[tid]=bi; __syncthreads();
  for(int o=512;o>0;o>>=1){
    if(tid<o && vals[tid+o]>vals[tid]){ vals[tid]=vals[tid+o]; idxs[tid]=idxs[tid+o]; }
    __syncthreads();
  }
  if(tid==0) *out=idxs[0];
}


// ---------- batched prefill kernels (T rows, one pass over weights) ----------
__global__ void embedCopyT(const uint16_t* __restrict__ embed,const int* __restrict__ ids,uint16_t* __restrict__ x,int H){
  int t=blockIdx.x; const uint16_t* row=embed+(size_t)ids[t]*H; uint16_t* dst=x+(size_t)t*H;
  for(int i=threadIdx.x;i<H;i+=blockDim.x) dst[i]=row[i];
}
__global__ void rmsNormT(const uint16_t* __restrict__ x,const uint16_t* __restrict__ w,float* __restrict__ out,int n,float eps){
  __shared__ float red[512]; int tid=threadIdx.x; const uint16_t* xr=x+(size_t)blockIdx.x*n;
  float ss=0.f; for(int i=tid;i<n;i+=blockDim.x){ float v=bf2f(xr[i]); ss+=v*v; }
  red[tid]=ss; __syncthreads();
  for(int o=256;o>0;o>>=1){ if(tid<o) red[tid]+=red[tid+o]; __syncthreads(); }
  float r=rsqrtf(red[0]/(float)n+eps);
  float* orow=out+(size_t)blockIdx.x*n;
  for(int i=tid;i<n;i+=blockDim.x) orow[i]=bf2f(xr[i])*r*bf2f(w[i]);
}
__global__ void rmsAddT(uint16_t* __restrict__ x,const uint16_t* __restrict__ y,const uint16_t* __restrict__ w,float* __restrict__ out,int n,float eps){
  __shared__ float red[512]; int tid=threadIdx.x;
  uint16_t* xr=x+(size_t)blockIdx.x*n; const uint16_t* yr=y+(size_t)blockIdx.x*n;
  float ss=0.f; for(int i=tid;i<n;i+=blockDim.x){ float v=bf2f(xr[i])+bf2f(yr[i]); ss+=v*v; }
  red[tid]=ss; __syncthreads();
  for(int o=256;o>0;o>>=1){ if(tid<o) red[tid]+=red[tid+o]; __syncthreads(); }
  float r=rsqrtf(red[0]/(float)n+eps);
  float* orow=out+(size_t)blockIdx.x*n;
  for(int i=tid;i<n;i+=blockDim.x){ float v=bf2f(xr[i])+bf2f(yr[i]); xr[i]=f2bf(v); orow[i]=v*r*bf2f(w[i]); }
}
template<int WMODE>
__global__ void gemmQKVT(const float* __restrict__ x,
  const void* __restrict__ qw,const void* __restrict__ kw,const void* __restrict__ vw,
  const float* __restrict__ qs,const float* __restrict__ ks,const float* __restrict__ vs,
  uint16_t* __restrict__ qy,uint16_t* __restrict__ ky,uint16_t* __restrict__ vy,
  int qr,int kr,int cols){
  extern __shared__ float xs[];
  int tid=threadIdx.x; int t=blockIdx.x;
  const float* xr=x+(size_t)t*cols;
  for(int i=tid;i<cols;i+=blockDim.x) xs[i]=xr[i];
  __syncthreads();
  int warp=tid>>5, lane=tid&31;
  int row=(int)blockIdx.y*8+warp;
  if(row>=qr+2*kr) return;
  const void* W; const float* S; uint16_t* Ybase; int r; int orow;
  if(row<qr){ W=qw;S=qs;Ybase=qy;r=row;orow=row; }
  else if(row<qr+kr){ W=kw;S=ks;Ybase=ky;r=row-qr;orow=r; }
  else { W=vw;S=vs;Ybase=vy;r=row-qr-kr;orow=r; }
  float acc = WMODE==1 ? gemvRowBf(xs,(const uint16_t*)W+(size_t)r*cols,cols,lane)
                       : gemvRowInt8(xs,(const int8_t*)W+(size_t)r*cols,S[r],cols,lane);
  if(lane==0) Ybase[(size_t)t*(Ybase==qy?qr:kr)+orow]=f2bf(acc);
}
template<int WMODE>
__global__ void gemmGateUpT(const float* __restrict__ x,
  const void* __restrict__ gw,const void* __restrict__ uw,
  const float* __restrict__ gs,const float* __restrict__ us,
  uint16_t* __restrict__ gy,uint16_t* __restrict__ uy,int inter,int cols){
  extern __shared__ float xs[];
  int tid=threadIdx.x; int t=blockIdx.x;
  const float* xr=x+(size_t)t*cols;
  for(int i=tid;i<cols;i+=blockDim.x) xs[i]=xr[i];
  __syncthreads();
  int warp=tid>>5, lane=tid&31;
  int row=(int)blockIdx.y*8+warp;
  if(row>=2*inter) return;
  const void* W; const float* S; uint16_t* Ybase; int r;
  if(row<inter){ W=gw;S=gs;Ybase=gy;r=row; } else { W=uw;S=us;Ybase=uy;r=row-inter; }
  float acc = WMODE==1 ? gemvRowBf(xs,(const uint16_t*)W+(size_t)r*cols,cols,lane)
                       : gemvRowInt8(xs,(const int8_t*)W+(size_t)r*cols,S[r],cols,lane);
  if(lane==0) Ybase[(size_t)t*inter+r]=f2bf(acc);
}
template<int WMODE>
__global__ void gemmOneT(const float* __restrict__ x,const void* __restrict__ W,
  const float* __restrict__ S,uint16_t* __restrict__ y,int rows,int cols){
  extern __shared__ float xs[];
  int tid=threadIdx.x; int t=blockIdx.x;
  const float* xr=x+(size_t)t*cols;
  for(int i=tid;i<cols;i+=blockDim.x) xs[i]=xr[i];
  __syncthreads();
  int warp=tid>>5, lane=tid&31;
  int row=(int)blockIdx.y*8+warp;
  if(row>=rows) return;
  float acc = WMODE==1 ? gemvRowBf(xs,(const uint16_t*)W+(size_t)row*cols,cols,lane)
                       : gemvRowInt8(xs,(const int8_t*)W+(size_t)row*cols,S[row],cols,lane);
  if(lane==0) y[(size_t)t*rows+row]=f2bf(acc);
}
__device__ __forceinline__ float ropeCosBj(int pos,int tid,const float* invF){ return cosf((float)pos*invF[tid&63]); }
__global__ void qkNormRopeT(const uint16_t* __restrict__ qsrc,const uint16_t* __restrict__ ksrc,
  const uint16_t* __restrict__ qw,const uint16_t* __restrict__ kw,
  const float* __restrict__ invFreq,float* __restrict__ qOut,uint16_t* __restrict__ kCache,
  const uint16_t* __restrict__ vsrc,uint16_t* __restrict__ vCache,
  int nHeads,int nKv,int cap,int headDim,int qr,int kr){
  int tot=nHeads+nKv;
  int h=blockIdx.x%tot, pos=blockIdx.x/tot, tid=threadIdx.x, half=headDim/2;
  __shared__ float red[128];
  bool isQ=h<nHeads; int hd=isQ?h:h-nHeads;
  const uint16_t* src=isQ?qsrc+(size_t)pos*qr+(size_t)h*headDim:ksrc+(size_t)pos*kr+(size_t)hd*headDim;
  const uint16_t* w=isQ?qw:kw;
  float v=bf2f(src[tid]);
  red[tid]=v*v; __syncthreads();
  for(int o=64;o>0;o>>=1){ if(tid<o) red[tid]+=red[tid+o]; __syncthreads(); }
  float r=rsqrtf(red[0]/(float)headDim+1e-6f);
  int partner=tid<half?tid+half:tid-half;
  float pv=bf2f(src[partner]);
  float n1=v*r*bf2f(w[tid]); float n2=pv*r*bf2f(w[partner]);
  float rot=tid<half?-n2:n2;
  float ang=(float)pos*invFreq[tid&63];
  float out=n1*cosf(ang)+rot*sinf(ang);
  if(isQ) qOut[(size_t)pos*qr+(size_t)h*headDim+tid]=out;
  else { kCache[(((size_t)hd*cap)+pos)*headDim+tid]=f2bf(out);
         vCache[(((size_t)hd*cap)+pos)*headDim+tid]=vsrc[(size_t)pos*kr+(size_t)hd*headDim+tid]; }
}
__global__ void attnPrefillT(const float* __restrict__ qF,const uint16_t* __restrict__ kCache,
  const uint16_t* __restrict__ vCache,float* __restrict__ out,
  int group,int cap,int qRows,int headDim,float scale){
  __shared__ float qs[128]; __shared__ float red[128];
  int h=blockIdx.x%(qRows/headDim), t=blockIdx.x/(qRows/headDim), tid=threadIdx.x, kv=h/group;
  qs[tid]=qF[(size_t)t*qRows+(size_t)h*headDim+tid];
  __syncthreads();
  const uint16_t* Kb=kCache+(size_t)kv*cap*headDim;
  const uint16_t* Vb=vCache+(size_t)kv*cap*headDim;
  float m=-1e30f,sum=0.f,acc=0.f;
  for(int s2=0;s2<=t;s2++){
    red[tid]=qs[tid]*bf2f(Kb[(size_t)s2*headDim+tid]);
    __syncthreads();
    for(int o=64;o>0;o>>=1){ if(tid<o) red[tid]+=red[tid+o]; __syncthreads(); }
    float score=red[0]*scale;
    float mNew=fmaxf(m,score); float corr=expf(m-mNew); float e=expf(score-mNew);
    sum=sum*corr+e; acc=acc*corr+e*bf2f(Vb[(size_t)s2*headDim+tid]); m=mNew;
    __syncthreads();
  }
  out[(size_t)t*qRows+(size_t)h*headDim+tid]=acc/sum;
}
__global__ void swigluT(const uint16_t* __restrict__ g,const uint16_t* __restrict__ u,float* __restrict__ o,int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n){ float gv=bf2f(g[i]); float sil=gv/(1.f+expf(-gv)); o[i]=sil*bf2f(u[i]); }
}
__global__ void addInPlaceT(uint16_t* __restrict__ x,const uint16_t* __restrict__ y,int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n) x[i]=f2bf(bf2f(x[i])+bf2f(y[i]));
}


// ---------- weight-stationary GEMM for prefill: one block computes TT tokens at once,
//            each weight element is loaded once and reused for all TT activations ----------
template<int TT>
__global__ void gemmQKVW(const float* __restrict__ x,
  const int8_t* __restrict__ qw,const int8_t* __restrict__ kw,const int8_t* __restrict__ vw,
  const float* __restrict__ qs,const float* __restrict__ ks,const float* __restrict__ vs,
  uint16_t* __restrict__ qy,uint16_t* __restrict__ ky,uint16_t* __restrict__ vy,
  int qr,int kr,int cols,int T){
  __shared__ float xs[TT][128];
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  int t0=blockIdx.x*TT;
  int row=(int)blockIdx.y*8+warp;
  int rows=qr+2*kr;
  const int8_t* Wm=qw; const float* S=qs; uint16_t* Y=qy; int r=0, ystride=qr; float sc=1.f;
  bool valid=row<rows;
  if(row<qr){ Wm=qw;S=qs;Y=qy;r=row;ystride=qr; }
  else if(row<qr+kr){ Wm=kw;S=ks;Y=ky;r=row-qr;ystride=kr; }
  else if(valid){ Wm=vw;S=vs;Y=vy;r=row-qr-kr;ystride=kr; }
  if(valid) sc=S[r];
  const int8_t* Wr=valid? Wm+(size_t)r*cols : nullptr;
  float acc[TT];
  #pragma unroll
  for(int t=0;t<TT;t++) acc[t]=0.f;
  for(int c0=0;c0<cols;c0+=128){
    for(int idx=tid;idx<TT*128;idx+=256){
      int t=idx>>7, i=idx&127; int gt=t0+t; if(gt>=T) gt=T-1;
      xs[t][i]=x[(size_t)gt*cols+c0+i];
    }
    __syncthreads();
    float w=0.f;
    if(valid){
      #pragma unroll
      for(int j=0;j<4;j++){
        int col=lane+32*j;
        w=(float)Wr[c0+col];
        #pragma unroll
        for(int t=0;t<TT;t++) acc[t]+=w*xs[t][col];
      }
    }
    __syncthreads();
  }
  if(valid){
    #pragma unroll
    for(int t=0;t<TT;t++){
      float a=acc[t];
      #pragma unroll
      for(int o=16;o>0;o>>=1) a+=__shfl_down_sync(0xffffffffu,a,o);
      if(lane==0 && t0+t<T) Y[(size_t)(t0+t)*ystride+r]=f2bf(a*sc);
    }
  }
}
template<int TT>
__global__ void gemmGateUpW(const float* __restrict__ x,
  const int8_t* __restrict__ gw,const int8_t* __restrict__ uw,
  const float* __restrict__ gs,const float* __restrict__ us,
  uint16_t* __restrict__ gy,uint16_t* __restrict__ uy,int inter,int cols,int T){
  __shared__ float xs[TT][128];
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  int t0=blockIdx.x*TT;
  int row=(int)blockIdx.y*8+warp;
  int rows=2*inter;
  const int8_t* Wm=gw; const float* S=gs; uint16_t* Y=gy; int r=0; float sc=1.f;
  bool valid=row<rows;
  if(row<inter){ Wm=gw;S=gs;Y=gy;r=row; } else if(valid){ Wm=uw;S=us;Y=uy;r=row-inter; }
  if(valid) sc=S[r];
  const int8_t* Wr=valid? Wm+(size_t)r*cols : nullptr;
  float acc[TT];
  #pragma unroll
  for(int t=0;t<TT;t++) acc[t]=0.f;
  for(int c0=0;c0<cols;c0+=128){
    for(int idx=tid;idx<TT*128;idx+=256){
      int t=idx>>7, i=idx&127; int gt=t0+t; if(gt>=T) gt=T-1;
      xs[t][i]=x[(size_t)gt*cols+c0+i];
    }
    __syncthreads();
    if(valid){
      #pragma unroll
      for(int j=0;j<4;j++){
        int col=lane+32*j;
        float w=(float)Wr[c0+col];
        #pragma unroll
        for(int t=0;t<TT;t++) acc[t]+=w*xs[t][col];
      }
    }
    __syncthreads();
  }
  if(valid){
    #pragma unroll
    for(int t=0;t<TT;t++){
      float a=acc[t];
      #pragma unroll
      for(int o=16;o>0;o>>=1) a+=__shfl_down_sync(0xffffffffu,a,o);
      if(lane==0 && t0+t<T) Y[(size_t)(t0+t)*inter+r]=f2bf(a*sc);
    }
  }
}
template<int TT>
__global__ void gemmOneW(const float* __restrict__ x,const int8_t* __restrict__ W,
  const float* __restrict__ S,uint16_t* __restrict__ y,int rows,int cols,int T){
  __shared__ float xs[TT][128];
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  int t0=blockIdx.x*TT;
  int row=(int)blockIdx.y*8+warp;
  bool valid=row<rows;
  const int8_t* Wr=valid? W+(size_t)row*cols : nullptr;
  float sc=valid?S[row]:1.f;
  float acc[TT];
  #pragma unroll
  for(int t=0;t<TT;t++) acc[t]=0.f;
  // cols may not be multiple of 128 in general: handle remainder by zero-padding loads guard
  for(int c0=0;c0<cols;c0+=128){
    int chunk=min(128, cols-c0);
    for(int idx=tid;idx<TT*128;idx+=256){
      int t=idx>>7, i=idx&127; int gt=t0+t; if(gt>=T) gt=T-1;
      xs[t][i]=(i<chunk)? x[(size_t)gt*cols+c0+i] : 0.f;
    }
    __syncthreads();
    if(valid){
      int jmax=(chunk+31)/32;
      #pragma unroll
      for(int j=0;j<4;j++){
        if(j<jmax){
          int col=lane+32*j; if(col>=chunk) col=chunk-1;
          float w=(col<chunk)?(float)Wr[c0+col]:0.f;
          #pragma unroll
          for(int t=0;t<TT;t++) acc[t]+=w*xs[t][col];
        }
      }
    }
    __syncthreads();
  }
  if(valid){
    #pragma unroll
    for(int t=0;t<TT;t++){
      float a=acc[t];
      #pragma unroll
      for(int o=16;o>0;o>>=1) a+=__shfl_down_sync(0xffffffffu,a,o);
      if(lane==0 && t0+t<T) y[(size_t)(t0+t)*rows+row]=f2bf(a*sc);
    }
  }
}

// ================= state =================
struct LayerW{
  uint16_t *inN,*postN,*qN,*kN;
  int8_t *qw,*kw,*vw,*ow,*gw,*uw,*dw;
  float *qs,*ks,*vs,*os,*gs,*us,*ds;
  const void *bw[7]; // bf16 fallbacks (unused if quant ok)
};
struct State{
  int L=0,H=0,I=0,NH=0,NK=0,D=128,V=0,cap=0;
  float eps=1e-6f; double theta=1e6;
  bool ok=false; bool quantized=true;
  const uint16_t* embed=nullptr;
  const uint16_t* finalN=nullptr;
  std::vector<LayerW> layers;
  int8_t* lmQ=nullptr; float* lmS=nullptr;
  uint16_t *kCache=nullptr,*vCache=nullptr;
  uint16_t *xBf,*qBf,*kBf,*vBf,*gateBf,*upBf,*midBf,*tmpBf,*attnBf;
  float *hnFp,*qFp,*attnFp,*logits,*invFreq;
  uint16_t *xBfT=nullptr,*qBfT=nullptr,*kBfT=nullptr,*vBfT=nullptr,*gateBfT=nullptr,*upBfT=nullptr,*attnBfT=nullptr,*tmpBfT=nullptr;
  float *hnFpT=nullptr,*qFpT=nullptr,*attnFpT=nullptr;
  int* idsT=nullptr; int pMaxT=0;
  int* tokOut=nullptr;
  int* tokPtr=nullptr; int* posPtr=nullptr;
  cudaGraphExec_t gFull=nullptr; cudaGraphExec_t gBare=nullptr;
  cudaStream_t stream=nullptr;
  void* pinTok=nullptr; void* pinPos=nullptr; void* pinOut=nullptr;
  int gFullCap=-1; int gBareCap=-1; bool gFullOk=false; bool gBareOk=false;
  float scale=0.088388f;
};
static State ST;

static void* xalloc(size_t bytes){ void* p=nullptr; CK(cudaMalloc(&p,bytes)); return p; }
static void xfree(void* p){ if(p) cudaFree(p); }

static void freeState(){
  for(auto& lw: ST.layers){
    xfree(lw.qw);xfree(lw.kw);xfree(lw.vw);xfree(lw.ow);xfree(lw.gw);xfree(lw.uw);xfree(lw.dw);
    xfree(lw.qs);xfree(lw.ks);xfree(lw.vs);xfree(lw.os);xfree(lw.gs);xfree(lw.us);xfree(lw.ds);
  }
  ST.layers.clear();
  xfree(ST.lmQ);xfree(ST.lmS);xfree(ST.kCache);xfree(ST.vCache);
  xfree(ST.xBfT);xfree(ST.qBfT);xfree(ST.kBfT);xfree(ST.vBfT);xfree(ST.gateBfT);xfree(ST.upBfT);xfree(ST.attnBfT);xfree(ST.tmpBfT);
  xfree(ST.hnFpT);xfree(ST.qFpT);xfree(ST.attnFpT);xfree(ST.idsT); ST.pMaxT=0;
  xfree(ST.xBf);xfree(ST.qBf);xfree(ST.kBf);xfree(ST.vBf);xfree(ST.gateBf);xfree(ST.upBf);
  xfree(ST.midBf);xfree(ST.tmpBf);xfree(ST.attnBf);xfree(ST.hnFp);xfree(ST.qFp);xfree(ST.attnFp);
  xfree(ST.logits);xfree(ST.invFreq);xfree(ST.tokOut);xfree(ST.tokPtr); ST.posPtr=nullptr; if(ST.pinTok){ cudaFreeHost(ST.pinTok); ST.pinTok=nullptr; } if(ST.pinPos){ cudaFreeHost(ST.pinPos); ST.pinPos=nullptr; } if(ST.pinOut){ cudaFreeHost(ST.pinOut); ST.pinOut=nullptr; }
  if(ST.stream){ cudaStreamSynchronize(ST.stream); cudaStreamDestroy(ST.stream); ST.stream=nullptr; }
  if(ST.gFull){ cudaGraphExecDestroy(ST.gFull); ST.gFull=nullptr; }
  if(ST.gBare){ cudaGraphExecDestroy(ST.gBare); ST.gBare=nullptr; }
  ST.gFullOk=ST.gBareOk=false; ST.gFullCap=ST.gBareCap=-1; ST.tokPtr=ST.posPtr=nullptr;
  ST.lmQ=nullptr;ST.ok=false;
}

static int8_t* quantize(const uint16_t* w,int rows,int cols,float** sOut){
  int8_t* q=(int8_t*)xalloc((size_t)rows*cols);
  float* s=(float*)xalloc((size_t)rows*4);
  quantRowKernel<<<rows,256>>>((const uint16_t*)w,q,s,rows,cols);
  *sOut=s; return q;
}

extern "C" JNIEXPORT jint JNICALL Java_org_bytedeco_inferpeak_FusedNative_nativeInit(
    JNIEnv* env,jclass clazz,jlongArray ptrs,jint L,jint H,jint I,jint NH,jint NK,jint D,jint V,
    jfloat eps,jdouble theta,jint cap,jboolean doQuant){
  freeState();
  ST.L=L;ST.H=H;ST.I=I;ST.NH=NH;ST.NK=NK;ST.D=D;ST.V=V;ST.cap=cap;ST.eps=eps;ST.theta=theta;
  ST.quantized = doQuant!=0;
  ST.scale = 1.0f/sqrtf((float)D);
  int qR=NH*D, kR=NK*D;
  std::vector<jlong> a(env->GetArrayLength(ptrs));
  env->GetLongArrayRegion(ptrs,0,(jsize)a.size(),a.data());
  // layout: [embed, finalNorm, per-layer x11: inN,postN,qN,kN,qw,kw,vw,ow,gw,uw,dw]
  ST.embed=(const uint16_t*)a[0]; ST.finalN=(const uint16_t*)a[1];
  ST.layers.resize(L);
  for(int l=0;l<L;l++){
    LayerW& lw=ST.layers[l];
    const jlong* p=&a[2+l*11];
    lw.inN=(uint16_t*)p[0]; lw.postN=(uint16_t*)p[1]; lw.qN=(uint16_t*)p[2]; lw.kN=(uint16_t*)p[3];
    const uint16_t* bw[7]={(const uint16_t*)p[4],(const uint16_t*)p[5],(const uint16_t*)p[6],(const uint16_t*)p[7],(const uint16_t*)p[8],(const uint16_t*)p[9],(const uint16_t*)p[10]};
    for(int i=0;i<7;i++) lw.bw[i]=bw[i];
    int rows_[7]={qR,kR,kR,H,I,I,H};
    int8_t** qp[7]={&lw.qw,&lw.kw,&lw.vw,&lw.ow,&lw.gw,&lw.uw,&lw.dw};
    float** sp[7]={&lw.qs,&lw.ks,&lw.vs,&lw.os,&lw.gs,&lw.us,&lw.ds};
    int cols_[7]={H,H,H,qR,H,H,I};
    if(ST.quantized) for(int i=0;i<7;i++) *qp[i]=quantize(bw[i],rows_[i],cols_[i],sp[i]);
  }
  if(ST.quantized) ST.lmQ=quantize(ST.embed,V,H,&ST.lmS);
  size_t kvBytes=(size_t)L*NK*cap*D*2;
  ST.kCache=(uint16_t*)xalloc(kvBytes); ST.vCache=(uint16_t*)xalloc(kvBytes);
  int mxH=max(H,NH*D);
  ST.xBf=(uint16_t*)xalloc(H*2); ST.qBf=(uint16_t*)xalloc(qR*2); ST.kBf=(uint16_t*)xalloc(kR*2); ST.vBf=(uint16_t*)xalloc(kR*2);
  ST.gateBf=(uint16_t*)xalloc(I*2); ST.upBf=(uint16_t*)xalloc(I*2); ST.midBf=(uint16_t*)xalloc(I*2);
  ST.tmpBf=(uint16_t*)xalloc(max(mxH,I)*2); ST.attnBf=(uint16_t*)xalloc(mxH*2);
  ST.hnFp=(float*)xalloc(max(H,I)*4); ST.qFp=(float*)xalloc(qR*4); ST.attnFp=(float*)xalloc(mxH*4);
  ST.logits=(float*)xalloc((size_t)V*4); ST.invFreq=(float*)xalloc(64*4); ST.tokOut=(int*)xalloc(4); ST.tokPtr=(int*)xalloc(8); ST.posPtr=ST.tokPtr+1;
  std::vector<float> inv(64);
  for(int j=0;j<64;j++) inv[j]=(float)pow(theta,-2.0*j/(double)D);
  CK(cudaMemcpy(ST.invFreq,inv.data(),64*4,cudaMemcpyHostToDevice));
  CK(cudaGetLastError());
  cudaError_t e=cudaDeviceSynchronize();
  ST.ok = (e==cudaSuccess && ST.kCache && ST.xBf);
  if(ST.ok && !ST.stream){ CK(cudaStreamCreateWithFlags(&ST.stream,cudaStreamNonBlocking)); CK(cudaHostAlloc(&ST.pinTok,4,cudaHostAllocDefault)); CK(cudaHostAlloc(&ST.pinPos,4,cudaHostAllocDefault)); CK(cudaHostAlloc(&ST.pinOut,4,cudaHostAllocDefault)); }
  fprintf(stderr,"[fused] init L=%d H=%d I=%d NH=%d NK=%d V=%d cap=%d quant=%d ok=%d err=%s\n",
          L,H,I,NH,NK,V,cap,(int)ST.quantized,(int)ST.ok,cudaGetErrorString(e));
  return ST.ok?0:1;
}

__global__ void bf2fpKernel(const uint16_t* __restrict__ x,float* __restrict__ y,int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n) y[i]=bf2f(x[i]);
}
static void emitStep(bool doHead){
  int L=ST.L,H=ST.H,I=ST.I,NH=ST.NH,NK=ST.NK,D=ST.D,V=ST.V,cap=ST.cap;
  int qR=NH*D,kR=NK*D,group=NH/NK;
  embedCopy<<<1,512,0,ST.stream>>>(ST.embed,ST.tokPtr,ST.xBf,H);
  for(int l=0;l<L;l++){
    LayerW& lw=ST.layers[l];
    uint16_t* kC=ST.kCache+(size_t)l*NK*cap*D;
    uint16_t* vC=ST.vCache+(size_t)l*NK*cap*D;
    rmsNorm1<<<1,512,0,ST.stream>>>(ST.xBf,lw.inN,ST.hnFp,H,ST.eps);
    if(ST.quantized){
      gemvQKV<0><<<(qR+2*kR+7)/8,256,(size_t)H*4,ST.stream>>>(ST.hnFp,lw.qw,lw.kw,lw.vw,lw.qs,lw.ks,lw.vs,ST.qBf,ST.kBf,ST.vBf,qR,kR,H);
    }else{
      gemvQKV<1><<<(qR+2*kR+7)/8,256,(size_t)H*4,ST.stream>>>(ST.hnFp,lw.bw[0],lw.bw[1],lw.bw[2],nullptr,nullptr,nullptr,ST.qBf,ST.kBf,ST.vBf,qR,kR,H);
    }
    qkNormRope<<<NH+NK,D,0,ST.stream>>>(ST.qBf,ST.kBf,lw.qN,lw.kN,ST.invFreq,ST.qFp,kC,ST.vBf,vC,NH,cap,ST.posPtr,D);
    attnWarp<<<(NH+3)/4,128,0,ST.stream>>>(ST.qFp,kC,vC,ST.attnFp,group,cap,ST.posPtr,D,ST.scale);
    // attnFp fp32 -> attnBf bf16 for O GEMV input reuse: convert in-place via tmp kernel below
    // (gemvOne reads fp32 x, so just use attnFp directly)
    if(ST.quantized) gemvOne<0><<<(H+7)/8,256,(size_t)(NH*D)*4,ST.stream>>>(ST.attnFp,lw.ow,lw.os,ST.tmpBf,H,NH*D);
    else gemvOne<1><<<(H+7)/8,256,(size_t)(NH*D)*4,ST.stream>>>(ST.attnFp,lw.bw[3],nullptr,ST.tmpBf,H,NH*D);
    rmsAdd1<<<1,512,0,ST.stream>>>(ST.xBf,ST.tmpBf,lw.postN,ST.hnFp,H,ST.eps);
    if(ST.quantized) gemvGateUp<0><<<(2*I+7)/8,256,(size_t)H*4,ST.stream>>>(ST.hnFp,lw.gw,lw.uw,lw.gs,lw.us,ST.gateBf,ST.upBf,I,H);
    else gemvGateUp<1><<<(2*I+7)/8,256,(size_t)H*4,ST.stream>>>(ST.hnFp,lw.bw[4],lw.bw[5],nullptr,nullptr,ST.gateBf,ST.upBf,I,H);
    swigluFp32<<<(I+255)/256,256,0,ST.stream>>>(ST.gateBf,ST.upBf,ST.hnFp,I);
    // down needs fp32 input: midBf is bf16; gemv reads fp32 xs -> convert mid to fp32 in hnFp tail? use separate buffer
    // hnFp currently holds post-norm (no longer needed): convert midBf->hnFp(I)
    // simple kernel inline via lambda-like launch: reuse swiglu output buffer as fp32 in tmpBf? tmpBf is bf16 small.
    // -> convert with a tiny kernel:
    if(ST.quantized) gemvOne<0><<<(H+7)/8,256,(size_t)I*4,ST.stream>>>(ST.hnFp,lw.dw,lw.ds,ST.tmpBf,H,I);
    else gemvOne<1><<<(H+7)/8,256,(size_t)I*4,ST.stream>>>(ST.hnFp,lw.bw[6],nullptr,ST.tmpBf,H,I);
    addInPlace<<<(H+1023)/1024,1024,0,ST.stream>>>(ST.xBf,ST.tmpBf,H);
  }
  if(!doHead) return;
  rmsNorm1<<<1,512,0,ST.stream>>>(ST.xBf,ST.finalN,ST.hnFp,H,ST.eps);
  gemvF32<<< (V+7)/8 ,256,(size_t)H*4,ST.stream>>>(ST.hnFp,ST.lmQ,ST.lmS,ST.logits,V,H);
  argmaxKernel<<<1,1024,0,ST.stream>>>(ST.logits,V,ST.tokOut);
}
static bool buildGraph(bool doHead){
  cudaGraph_t g=nullptr;
  cudaError_t e=cudaStreamBeginCapture(ST.stream,cudaStreamCaptureModeGlobal);
  if(e!=cudaSuccess){ { static bool warned=false; if(!warned){ warned=true; fprintf(stderr,"[fused] graph begin (%d) failed: %s\n",(int)doHead,cudaGetErrorString(e)); } } cudaGetLastError(); return false; }
  emitStep(doHead);
  e=cudaStreamEndCapture(ST.stream,&g);
  if(e!=cudaSuccess || !g){ fprintf(stderr,"[fused] graph end (%d) failed: %s\n",(int)doHead,cudaGetErrorString(e)); cudaGetLastError(); if(g) cudaGraphDestroy(g); return false; }
  cudaGraphExec_t ex=nullptr;
  e=cudaGraphInstantiate(&ex,g,nullptr,nullptr,0);
  cudaGraphDestroy(g);
  if(e!=cudaSuccess || !ex){ fprintf(stderr,"[fused] graph instantiate (%d) failed: %s\n",(int)doHead,cudaGetErrorString(e)); cudaGetLastError(); return false; }
  if(doHead){ if(ST.gFull) cudaGraphExecDestroy(ST.gFull); ST.gFull=ex; ST.gFullCap=ST.cap; ST.gFullOk=true; }
  else { if(ST.gBare) cudaGraphExecDestroy(ST.gBare); ST.gBare=ex; ST.gBareCap=ST.cap; ST.gBareOk=true; }
  fprintf(stderr,"[fused] CUDA graph captured doHead=%d cap=%d\n",(int)doHead,ST.cap);
  return true;
}
static jint stepImpl(jint token,jint pos,bool doHead){
  if(!ST.ok){ fprintf(stderr,"[fused] step not ok\n"); return -1; }
  if(!ST.quantized) return -2;
  // Pageable staging: driver copies the 8B to its internal staging buffer before
  // returning, so the stack buffer is safe to reuse on the next step while the
  // DMA itself stays ordered on ST.stream ahead of the graph launch.
  { int tp[2]={token,pos}; CK(cudaMemcpyAsync(ST.tokPtr,tp,8,cudaMemcpyHostToDevice,ST.stream)); }
  { static int noG=-1; if(noG<0) noG=getenv("INFERPEAK_NO_GRAPH")?1:0;
    if(noG){ emitStep(doHead); if(!doHead) return 0; CK(cudaStreamSynchronize(ST.stream)); int o=-1; CK(cudaMemcpy(&o,ST.tokOut,4,cudaMemcpyDeviceToHost)); { static int d2=-1; if(d2<0) d2=getenv("INFERPEAK_FUSED_DEBUG")?1:0; if(d2) fprintf(stderr,"[fuseddbg-nograph] pos=%d in=%d out=%d\n",pos,token,o); } return o; } }
  bool built=false;
  if(doHead){
    if(!ST.gFullOk || ST.gFullCap!=ST.cap) built=buildGraph(true);
    if(ST.gFullOk){ CK(cudaGraphLaunch(ST.gFull,ST.stream)); built=false; }
  }else{
    if(!ST.gBareOk || ST.gBareCap!=ST.cap) built=buildGraph(false);
    if(ST.gBareOk){ CK(cudaGraphLaunch(ST.gBare,ST.stream)); built=false; }
  }
  if(built){
    // graph capture just happened on this call's launches: they were captured, not executed -> relaunch
    if(doHead) CK(cudaGraphLaunch(ST.gFull,ST.stream)); else CK(cudaGraphLaunch(ST.gBare,ST.stream));
  }else if(!doHead){
    // bare path via graph already launched above; if graph unavailable emitStep ran? no: emit only inside capture.
    // (buildGraph failure falls through with nothing executed -> handled by caller retry without graph? mark error)
    if(doHead==false && !(ST.gBareOk)){ emitStep(false); }
  }
  if(doHead && !ST.gFullOk){ /* fallback: emit ran during failed capture? re-emit */ emitStep(true); }
  if(!doHead) return 0;
  CK(cudaMemcpyAsync(ST.pinOut,ST.tokOut,4,cudaMemcpyDeviceToHost,ST.stream));
  CK(cudaStreamSynchronize(ST.stream));
  int out=*(int*)ST.pinOut;
  { static int dbg = -1; if(dbg<0) dbg = getenv("INFERPEAK_FUSED_DEBUG") ? 1 : 0;
    if(dbg) fprintf(stderr,"[fuseddbg] pos=%d in=%d out=%d gFullOk=%d gBareOk=%d built=%d\n",pos,token,out,(int)ST.gFullOk,(int)ST.gBareOk,(int)built); }
  return out;
}
extern "C" JNIEXPORT jint JNICALL Java_org_bytedeco_inferpeak_FusedNative_nativeStep(
    JNIEnv* env,jclass clazz,jint token,jint pos){ return stepImpl(token,pos,true); }
extern "C" JNIEXPORT jint JNICALL Java_org_bytedeco_inferpeak_FusedNative_nativeStepBare(
    JNIEnv* env,jclass clazz,jint token,jint pos){ return stepImpl(token,pos,false); }

extern "C" JNIEXPORT jint JNICALL Java_org_bytedeco_inferpeak_FusedNative_nativeResizeKV(
    JNIEnv* env,jclass clazz,jint cap){
  if(!ST.ok || cap<=0) return -1;
  if(cap<=ST.cap) return 0; // grow-only: avoid realloc per prompt
  ST.gFullOk=ST.gBareOk=false;
  xfree(ST.kCache); xfree(ST.vCache);
  size_t kvBytes=(size_t)ST.L*ST.NK*cap*ST.D*2;
  ST.kCache=(uint16_t*)xalloc(kvBytes); ST.vCache=(uint16_t*)xalloc(kvBytes);
  ST.cap=cap;
  cudaError_t e=cudaDeviceSynchronize();
  return (e==cudaSuccess && ST.kCache && ST.vCache) ? 0 : 1;
}
// Copy torch prefill KV [L][NK,cap,D] contiguous per layer into native cache (same cap).
extern "C" JNIEXPORT jint JNICALL Java_org_bytedeco_inferpeak_FusedNative_nativeImportKV(
    JNIEnv* env,jclass clazz,jlongArray kPtrs,jlongArray vPtrs,jint elemsPerLayer){
  if(!ST.ok) return -1;
  int L=env->GetArrayLength(kPtrs);
  if(L!=ST.L || env->GetArrayLength(vPtrs)!=ST.L) return -2;
  std::vector<jlong> ka(L), va(L);
  env->GetLongArrayRegion(kPtrs,0,L,ka.data());
  env->GetLongArrayRegion(vPtrs,0,L,va.data());
  size_t bytes=(size_t)elemsPerLayer*2;
  for(int l=0;l<L;l++){
    CK(cudaMemcpyAsync(ST.kCache+(size_t)l*elemsPerLayer,(const void*)ka[l],bytes,cudaMemcpyDeviceToDevice,0));
    CK(cudaMemcpyAsync(ST.vCache+(size_t)l*elemsPerLayer,(const void*)va[l],bytes,cudaMemcpyDeviceToDevice,0));
  }
  cudaError_t e=cudaDeviceSynchronize();
  return e==cudaSuccess ? 0 : 3;
}

static bool ensurePrefillBuf(int T){
  if(T<=ST.pMaxT && ST.xBfT) return true;
  int qR=ST.NH*ST.D, kR=ST.NK*ST.D;
  xfree(ST.xBfT);xfree(ST.qBfT);xfree(ST.kBfT);xfree(ST.vBfT);xfree(ST.gateBfT);xfree(ST.upBfT);xfree(ST.attnBfT);xfree(ST.tmpBfT);
  xfree(ST.hnFpT);xfree(ST.qFpT);xfree(ST.attnFpT);xfree(ST.idsT);
  ST.xBfT=(uint16_t*)xalloc((size_t)T*ST.H*2);
  ST.hnFpT=(float*)xalloc((size_t)T*(size_t)max(ST.H,ST.I)*4);
  ST.qBfT=(uint16_t*)xalloc((size_t)T*qR*2); ST.kBfT=(uint16_t*)xalloc((size_t)T*kR*2); ST.vBfT=(uint16_t*)xalloc((size_t)T*kR*2);
  ST.gateBfT=(uint16_t*)xalloc((size_t)T*ST.I*2); ST.upBfT=(uint16_t*)xalloc((size_t)T*ST.I*2);
  ST.attnBfT=(uint16_t*)xalloc((size_t)T*qR*2); ST.tmpBfT=(uint16_t*)xalloc((size_t)T*ST.H*2);
  ST.qFpT=(float*)xalloc((size_t)T*qR*4); ST.attnFpT=(float*)xalloc((size_t)T*qR*4);
  ST.idsT=(int*)xalloc((size_t)T*4);
  ST.pMaxT=(ST.xBfT&&ST.hnFpT&&ST.qFpT)?T:0;
  return ST.pMaxT>0;
}
extern "C" JNIEXPORT jint JNICALL Java_org_bytedeco_inferpeak_FusedNative_nativePrefill(
    JNIEnv* env,jclass clazz,jintArray ids){
  if(!ST.ok || !ST.quantized) return -1;
  int T=env->GetArrayLength(ids);
  if(T<=0) return -2;
  if(T>ST.cap) return -3;
  if(!ensurePrefillBuf(T)) return -4;
  std::vector<int> h(T);
  env->GetIntArrayRegion(ids,0,T,h.data());
  CK(cudaMemcpyAsync(ST.idsT,h.data(),(size_t)T*4,cudaMemcpyHostToDevice,ST.stream));
  int L=ST.L,H=ST.H,I=ST.I,NH=ST.NH,NK=ST.NK,D=ST.D,V=ST.V,cap=ST.cap;
  int qR=NH*D,kR=NK*D,group=NH/NK;
  embedCopyT<<<T,512,0,ST.stream>>>(ST.embed,ST.idsT,ST.xBfT,H);
  for(int l=0;l<L;l++){
    LayerW& lw=ST.layers[l];
    uint16_t* kC=ST.kCache+(size_t)l*NK*cap*D;
    uint16_t* vC=ST.vCache+(size_t)l*NK*cap*D;
    rmsNormT<<<T,512,0,ST.stream>>>(ST.xBfT,lw.inN,ST.hnFpT,H,ST.eps);
    // weight-stationary GEMM: TT=16 tokens share one weight pass (32 when T large enough)
    if(T>16){
      dim3 g1((T+31)/32,(qR+2*kR+7)/8);
      gemmQKVW<32><<<g1,256,0,ST.stream>>>(ST.hnFpT,lw.qw,lw.kw,lw.vw,lw.qs,lw.ks,lw.vs,ST.qBfT,ST.kBfT,ST.vBfT,qR,kR,H,T);
    }else{
      dim3 g1((T+15)/16,(qR+2*kR+7)/8);
      gemmQKVW<16><<<g1,256,0,ST.stream>>>(ST.hnFpT,lw.qw,lw.kw,lw.vw,lw.qs,lw.ks,lw.vs,ST.qBfT,ST.kBfT,ST.vBfT,qR,kR,H,T);
    }
    qkNormRopeT<<<(NH+NK)*T,D,0,ST.stream>>>(ST.qBfT,ST.kBfT,lw.qN,lw.kN,ST.invFreq,ST.qFpT,kC,ST.vBfT,vC,NH,NK,cap,D,qR,kR);
    attnPrefillT<<<NH*T,128,0,ST.stream>>>(ST.qFpT,kC,vC,ST.attnFpT,group,cap,qR,D,ST.scale);
    if(T>16){ dim3 g2((T+31)/32,(H+7)/8); gemmOneW<32><<<g2,256,0,ST.stream>>>(ST.attnFpT,lw.ow,lw.os,ST.tmpBfT,H,qR,T); }
    else { dim3 g2((T+15)/16,(H+7)/8); gemmOneW<16><<<g2,256,0,ST.stream>>>(ST.attnFpT,lw.ow,lw.os,ST.tmpBfT,H,qR,T); }
    rmsAddT<<<T,512,0,ST.stream>>>(ST.xBfT,ST.tmpBfT,lw.postN,ST.hnFpT,H,ST.eps);
    if(T>16){ dim3 g3((T+31)/32,(2*I+7)/8); gemmGateUpW<32><<<g3,256,0,ST.stream>>>(ST.hnFpT,lw.gw,lw.uw,lw.gs,lw.us,ST.gateBfT,ST.upBfT,I,H,T); }
    else { dim3 g3((T+15)/16,(2*I+7)/8); gemmGateUpW<16><<<g3,256,0,ST.stream>>>(ST.hnFpT,lw.gw,lw.uw,lw.gs,lw.us,ST.gateBfT,ST.upBfT,I,H,T); }
    { int n=T*I; swigluT<<<(n+255)/256,256,0,ST.stream>>>(ST.gateBfT,ST.upBfT,ST.hnFpT,n); }
    if(T>16){ dim3 g4((T+31)/32,(H+7)/8); gemmOneW<32><<<g4,256,0,ST.stream>>>(ST.hnFpT,lw.dw,lw.ds,ST.tmpBfT,H,I,T); }
    else { dim3 g4((T+15)/16,(H+7)/8); gemmOneW<16><<<g4,256,0,ST.stream>>>(ST.hnFpT,lw.dw,lw.ds,ST.tmpBfT,H,I,T); }
    { int n=T*H; addInPlaceT<<<(n+1023)/1024,1024,0,ST.stream>>>(ST.xBfT,ST.tmpBfT,n); }
  }
  CK(cudaMemcpyAsync(ST.xBf,ST.xBfT+(size_t)(T-1)*H,(size_t)H*2,cudaMemcpyDeviceToDevice,ST.stream));
  rmsNorm1<<<1,512,0,ST.stream>>>(ST.xBf,ST.finalN,ST.hnFp,H,ST.eps);
  gemvF32<<<(V+7)/8,256,(size_t)H*4,ST.stream>>>(ST.hnFp,ST.lmQ,ST.lmS,ST.logits,V,H);
  argmaxKernel<<<1,1024,0,ST.stream>>>(ST.logits,V,ST.tokOut);
  CK(cudaMemcpyAsync(ST.pinOut,ST.tokOut,4,cudaMemcpyDeviceToHost,ST.stream));
  CK(cudaStreamSynchronize(ST.stream));
  int out=*(int*)ST.pinOut;
  { static int dbg=-1; if(dbg<0) dbg=getenv("INFERPEAK_FUSED_DEBUG")?1:0;
    if(dbg) fprintf(stderr,"[fusedprefill] T=%d first=%d cap=%d\n",T,out,cap); }
  return out;
}
extern "C" JNIEXPORT void JNICALL Java_org_bytedeco_inferpeak_FusedNative_nativeFree(JNIEnv* env,jclass clazz){
  freeState();
}
extern "C" JNIEXPORT jint JNICALL Java_org_bytedeco_inferpeak_FusedNative_nativeLastError(JNIEnv* env,jclass clazz){
  return (int)cudaGetLastError();
}
