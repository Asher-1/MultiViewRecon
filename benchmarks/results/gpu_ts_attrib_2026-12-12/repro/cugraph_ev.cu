#include <cstdio>
#include <cuda_runtime.h>
__global__ void k(float*p,int n){int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) p[i]*=2.0f;}
int main(){
  float *d; cudaMalloc(&d, 1024*sizeof(float));
  cudaStream_t s; cudaStreamCreate(&s);
  cudaEvent_t e[4];
  for(int i=0;i<4;i++) cudaEventCreate(&e[i]);
  cudaError_t err;
  err = cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed);
  printf("begin err=%d %s\n",(int)err,cudaGetErrorString(err));
  err = cudaEventRecord(e[0], s); printf("rec0 err=%d %s\n",(int)err,cudaGetErrorString(err));
  err = cudaEventRecord(e[1], s); printf("rec1 err=%d %s\n",(int)err,cudaGetErrorString(err));
  k<<<1,256,0,s>>>(d,1024);
  err = cudaEventRecord(e[2], s); printf("rec2 err=%d %s\n",(int)err,cudaGetErrorString(err));
  err = cudaEventRecord(e[3], s); printf("rec3 err=%d %s\n",(int)err,cudaGetErrorString(err));
  cudaGraph_t g; err = cudaStreamEndCapture(s, &g); printf("end err=%d %s\n",(int)err,cudaGetErrorString(err));
  cudaGraphExec_t ge; err = cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0); printf("inst err=%d %s\n",(int)err,cudaGetErrorString(err));
  err = cudaGraphLaunch(ge, s); printf("launch err=%d %s\n",(int)err,cudaGetErrorString(err));
  err = cudaStreamSynchronize(s); printf("sync err=%d %s\n",(int)err,cudaGetErrorString(err));
  float ms=0;
  err = cudaEventElapsedTime(&ms, e[0], e[1]); printf("el01 err=%d %s ms=%f\n",(int)err,cudaGetErrorString(err),ms);
  err = cudaEventElapsedTime(&ms, e[1], e[2]); printf("el12 err=%d %s ms=%f\n",(int)err,cudaGetErrorString(err),ms);
  return 0;
}
