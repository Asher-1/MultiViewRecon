#include <cstdio>
#include <cuda_runtime.h>
__global__ void k(float*p,int n){int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) p[i]*=2.0f;}
static void rep(const char*t, cudaError_t e){ printf("%-40s err=%d %s\n", t, (int)e, cudaGetErrorString(e)); }
int main(){
  float *d; cudaMalloc(&d, 1024*sizeof(float));
  cudaStream_t s; cudaStreamCreate(&s);
  float ms=0;
  for (int variant = 0; variant < 3; variant++) {
    cudaEvent_t e[2];
    for(int i=0;i<2;i++) {
      if (variant==0) cudaEventCreate(&e[i]);
      else if (variant==1) cudaEventCreateWithFlags(&e[i], cudaEventBlockingSync);
      else cudaEventCreateWithFlags(&e[i], cudaEventDisableTiming);
    }
    cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed);
    if (variant < 2) { cudaEventRecord(e[0], s); k<<<1,256,0,s>>>(d,1024); cudaEventRecord(e[1], s); }
    else { cudaEventRecordWithFlags(e[0], s, cudaEventRecordExternal); k<<<1,256,0,s>>>(d,1024); cudaEventRecordWithFlags(e[1], s, cudaEventRecordExternal); }
    cudaGraph_t g; cudaStreamEndCapture(s, &g);
    cudaGraphExec_t ge; cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0);
    cudaGraphLaunch(ge, s); cudaStreamSynchronize(s);
    char buf[64];
    snprintf(buf,sizeof buf,"variant %d elapsed", variant);
    rep(buf, cudaEventElapsedTime(&ms, e[0], e[1]));
    printf("   ms=%f\n", ms);
    snprintf(buf,sizeof buf,"variant %d query", variant);
    rep(buf, cudaEventQuery(e[0]));
    cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
    cudaEventDestroy(e[0]); cudaEventDestroy(e[1]);
  }
  // explicit node API
  {
    cudaEvent_t e[2]; cudaEventCreate(&e[0]); cudaEventCreate(&e[1]);
    cudaGraph_t g; cudaGraphCreate(&g, 0);
    cudaGraphNode_t n0, n1, nk;
    cudaKernelNodeParams kp{}; void* args[] = {&d, nullptr}; int nn=1024; args[1]=&nn;
    kp.func=(void*)k; kp.gridDim=dim3(1); kp.blockDim=dim3(256); kp.sharedMemBytes=0; kp.kernelParams=args; kp.extra=nullptr;
    cudaGraphAddKernelNode(&nk, g, nullptr, 0, &kp);
    cudaGraphAddEventRecordNode(&n0, g, nullptr, 0, e[0]);
    cudaGraphAddEventRecordNode(&n1, g, nullptr, 0, e[1]);
    cudaGraphAddDependencies(g, &n0, &nk, 1);
    cudaGraphAddDependencies(g, &nk, &n1, 1);
    cudaGraphExec_t ge; cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0);
    cudaGraphLaunch(ge, s); cudaStreamSynchronize(s);
    rep("explicit node API elapsed", cudaEventElapsedTime(&ms, e[0], e[1]));
    printf("   ms=%f\n", ms);
  }
  return 0;
}
