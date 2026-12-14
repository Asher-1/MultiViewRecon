// sm_clock_probe.cu — measure the ACTUAL SM frequency on the device.
// %clock64 counts SM clock cycles, %globaltimer counts nanoseconds, so
// d(clock64)/d(globaltimer) is the real SM frequency of that instant, immune to
// the stale nvidia-smi clocks.sm reading (AGENTS pitfall #82).
// One thread on one SM: negligible power, so it does not perturb the clock the
// measured workload is running at.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

__global__ void probe(unsigned long long * clk, unsigned long long * tm,
                      unsigned * sink, int n) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    unsigned acc = 1u;
    unsigned long long c0 = clock64();
    unsigned long long t0 = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
#pragma unroll 1
    for (int i = 0; i < n; ++i) {
        acc = acc * 1664525u + 1013904223u + (unsigned) i;
    }
    unsigned long long c1 = clock64();
    unsigned long long t1 = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    clk[0]  = c1 - c0;
    tm[0]   = t1 - t0;
    sink[0] = acc;
}

int main(int argc, char ** argv) {
    const int seconds = argc > 1 ? atoi(argv[1]) : 10;
    const int n       = argc > 2 ? atoi(argv[2]) : 50000000;
    unsigned long long * d_clk = nullptr, * d_tm = nullptr;
    unsigned * d_sink = nullptr;
    cudaMalloc(&d_clk,  sizeof(unsigned long long));
    cudaMalloc(&d_tm,   sizeof(unsigned long long));
    cudaMalloc(&d_sink, sizeof(unsigned));
    for (int i = 0; i < seconds * 10; ++i) {
        probe<<<1, 1>>>(d_clk, d_tm, d_sink, n);
        cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { printf("launch err: %s\n", cudaGetErrorString(e)); return 1; }
        unsigned long long h_clk = 0, h_tm = 0;
        cudaMemcpy(&h_clk, d_clk, sizeof(h_clk), cudaMemcpyDeviceToHost);
        cudaMemcpy(&h_tm,  d_tm,  sizeof(h_tm),  cudaMemcpyDeviceToHost);
        printf("%7.1f MHz  (dclk=%llu cyc, dtm=%llu ns)\n",
               h_tm ? (double) h_clk / (double) h_tm * 1000.0 : 0.0, h_clk, h_tm);
        fflush(stdout);
    }
    return 0;
}
