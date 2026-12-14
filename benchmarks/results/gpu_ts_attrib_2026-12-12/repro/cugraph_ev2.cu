#include <cstdio>
#include <cuda_runtime.h>
__global__ void k(float*p,int n){int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) p[i]*=2.0f;}
static void rep(const char*t, cudaError_t e){ printf("%-28s err=%d %s\n", t, (int)e, cudaGetErrorString(e)); }
int main(){
  int dv=0, rv=0; cudaDriverGetVersion(&dv); cudaRuntimeGetVersion(&rv);
  printf("driver=%d runtime=%d\n", dv, rv);
  float *d; cudaMalloc(&d, 1024*sizeof(float));
  cudaStream_t s; cudaStreamCreate(&s);
  cudaEvent_t e[4];
  for(int i=0;i<4;i++) cudaEventCreate(&e[i]);
  cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed);
  cudaEventRecord(e[0], s); cudaEventRecord(e[1], s);
  k<<<1,256,0,s>>>(d,1024);
  cudaEventRecord(e[2], s); cudaEventRecord(e[3], s);
  cudaGraph_t g; cudaStreamEndCapture(s, &g);
  cudaGraphExec_t ge; cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0);
  cudaGraphLaunch(ge, s); cudaStreamSynchronize(s);
  rep("eventQuery e0", cudaEventQuery(e[0]));
  rep("eventQuery e2", cudaEventQuery(e[2]));
  float ms=0;
  rep("elapsed e0-e1 (graph)", cudaEventElapsedTime(&ms, e[0], e[1]));
  printf("  ms=%f\n", ms);
  // second launch
  cudaGraphLaunch(ge, s); cudaStreamSynchronize(s);
  rep("elapsed e0-e1 (2nd launch)", cudaEventElapsedTime(&ms, e[0], e[1]));
  printf("  ms=%f\n", ms);
  // stream (non-graph) path for comparison
  cudaEvent_t f[2]; cudaEventCreate(&f[0]); cudaEventCreate(&f[1]);
  cudaEventRecord(f[0], s); k<<<1,256,0,s>>>(d,1024); cudaEventRecord(f[1], s);
  cudaStreamSynchronize(s);
  rep("elapsed f0-f1 (stream)", cudaEventElapsedTime(&ms, f[0], f[1]));
  printf("  ms=%f\n", ms);
  // graph with a stream-recorded pair around it
  cudaEvent_t h[2]; cudaEventCreate(&h[0]); cudaEventCreate(&h[1]);
  cudaEventRecord(h[0], s); cudaGraphLaunch(ge, s); cudaEventRecord(h[1], s);
  cudaStreamSynchronize(s);
  rep("elapsed h0-h1 (around graph)", cudaEventElapsedTime(&ms, h[0], h[1]));
  printf("  ms=%f\n", ms);
  // record an event in the graph AND re-record it on the stream afterwards
  cudaEventRecord(e[0], s); cudaEventRecord(e[1], s); cudaStreamSynchronize(s);
  rep("elapsed e0-e1 (re-recorded)", cudaEventElapsedTime(&ms, e[0], e[1]));
  printf("  ms=%f\n", ms);
  return 0;
}
