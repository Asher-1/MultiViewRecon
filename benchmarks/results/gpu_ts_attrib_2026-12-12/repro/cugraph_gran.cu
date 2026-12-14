#include <cstdio>
#include <cstdint>
#include <vector>
#include <cuda_runtime.h>
__global__ void spin(long long cycles){ long long t0=clock64(); while(clock64()-t0 < cycles); }
__global__ void marker(uint64_t* out,int idx){
  if (threadIdx.x==0 && blockIdx.x==0){ uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); out[idx]=t; }
}
int main(){
  cudaDeviceProp p; cudaGetDeviceProperties(&p,0);
  printf("clockRate=%d kHz  globaltimerResolution? n/a\n", p.clockRate);
  float *d; cudaMalloc(&d, 1024);
  uint64_t *ts; cudaMalloc(&ts, 64*sizeof(uint64_t));
  std::vector<uint64_t> h(64);
  cudaStream_t s; cudaStreamCreate(&s);
  // cycles for ~1,10,100 us at the SM clock
  const double ghz = p.clockRate/1e6;
  long long cyc[4] = {(long long)(1*ghz*1000), (long long)(10*ghz*1000), (long long)(100*ghz*1000), (long long)(0.1*ghz*1000)};
  const char* nm[4] = {"1us","10us","100us","0.1us"};
  spin<<<1,1,0,s>>>(1000); cudaStreamSynchronize(s);
  cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed);
  marker<<<1,1,0,s>>>(ts,0);
  marker<<<1,1,0,s>>>(ts,1);
  for (int i=0;i<4;i++){ spin<<<1,1,0,s>>>(cyc[i]); marker<<<1,1,0,s>>>(ts,i+2); }
  cudaGraph_t g; cudaStreamEndCapture(s,&g);
  cudaGraphExec_t ge; cudaGraphInstantiate(&ge,g,nullptr,nullptr,0);
  cudaGraphLaunch(ge,s); cudaStreamSynchronize(s);
  cudaMemcpy(h.data(), ts, 6*sizeof(uint64_t), cudaMemcpyDeviceToHost);
  printf("cal (marker->marker, no work) = %.3f us\n", (h[1]-h[0])/1000.0);
  for (int i=0;i<4;i++) printf("spin %-6s -> %.3f us\n", nm[i], (h[i+2]-h[i+1])/1000.0);
  // raw consecutive marker deltas (granularity probe)
  cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed);
  for (int i=0;i<32;i++) marker<<<1,1,0,s>>>(ts,i);
  cudaStreamEndCapture(s,&g); cudaGraphInstantiate(&ge,g,nullptr,nullptr,0);
  cudaGraphLaunch(ge,s); cudaStreamSynchronize(s);
  cudaMemcpy(h.data(), ts, 32*sizeof(uint64_t), cudaMemcpyDeviceToHost);
  printf("32 back-to-back markers, raw ns deltas: ");
  for (int i=1;i<32;i++) printf("%llu ", (unsigned long long)(h[i]-h[i-1]));
  printf("\n");
  return 0;
}
