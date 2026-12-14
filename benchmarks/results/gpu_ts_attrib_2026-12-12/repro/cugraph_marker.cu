#include <cstdio>
#include <cstdint>
#include <vector>
#include <cuda_runtime.h>
__global__ void k(float*p,int n,int iters){int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){ float v=p[i]; for(int j=0;j<iters;j++) v=v*1.0001f+0.0001f; p[i]=v; }}
__global__ void marker(uint64_t* out,int idx){
  if (threadIdx.x==0 && blockIdx.x==0){
    uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    out[idx]=t;
  }
}
int main(){
  const int N = 8;
  float *d; cudaMalloc(&d, 1<<20);
  uint64_t *ts; cudaMalloc(&ts, (N+2)*sizeof(uint64_t));
  std::vector<uint64_t> h(N+2);
  cudaStream_t s; cudaStreamCreate(&s);
  // warm
  k<<<64,256,0,s>>>(d,1<<20,1); cudaStreamSynchronize(s);
  cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed);
  marker<<<1,1,0,s>>>(ts,0);
  marker<<<1,1,0,s>>>(ts,1);
  for (int i=0;i<N;i++){ k<<<64,256,0,s>>>(d,1<<20, i==0?1:(i==1?50:200)); marker<<<1,1,0,s>>>(ts,i+2); }
  cudaGraph_t g; cudaStreamEndCapture(s,&g);
  cudaGraphExec_t ge; cudaGraphInstantiate(&ge,g,nullptr,nullptr,0);
  cudaGraphLaunch(ge,s); cudaStreamSynchronize(s);
  cudaMemcpy(h.data(), ts, (N+2)*sizeof(uint64_t), cudaMemcpyDeviceToHost);
  printf("cal (marker0->marker1) = %.3f us\n", (h[1]-h[0])/1000.0);
  for (int i=0;i<N;i++) printf("node %d (iters=%3d) = %.3f us\n", i, i==0?1:(i==1?50:200), (h[i+2]-h[i+1])/1000.0);
  // second launch: same graph replayed
  cudaGraphLaunch(ge,s); cudaStreamSynchronize(s);
  cudaMemcpy(h.data(), ts, (N+2)*sizeof(uint64_t), cudaMemcpyDeviceToHost);
  printf("--- replay ---\ncal = %.3f us\n", (h[1]-h[0])/1000.0);
  for (int i=0;i<N;i++) printf("node %d = %.3f us\n", i, (h[i+2]-h[i+1])/1000.0);
  return 0;
}
