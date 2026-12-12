// Microbench: ggml CPU im2col_f32 — the CURRENT channel-strided thread split
// vs a contiguous channel-block split, with a bit-exactness check.
//
// Why this exists
// ---------------
// `perf` on the moge3 CPU arm (RESULTS.md 14.4d) puts
// `ggml_compute_forward_im2col` at 15.6% of a 2.95 s run (~460 ms) — the only
// cpp-side CPU lever with real headroom, since the 46-49% GEMM share is a
// tinyBLAS-vs-MKL library gap and this CPU (i9-14900K, Raptor Lake) has no
// AVX512 to reclaim.
//
// The current kernel parallelises over INPUT CHANNELS with a STRIDE:
//
//     for (iic = ith; iic < IC; iic += nth) {
//         float * dst_data = wdata + (in*OH*OW + ioh*OW + iow)*(IC*KH*KW);
//         ... dst_data[iic*(KH*KW) + ikh*KW + ikw] = ...      // KH*KW = 9
//     }
//
// So for a fixed (in, ioh, iow) row, thread t writes floats
// [t*9, t*9+9), [(t+nth)*9, ...), i.e. ADJACENT threads write ADJACENT
// 36-byte blocks of the same 64-byte cache line. With nth = 24 every line is
// written by 2+ cores and each store bounces the line between cores: false
// sharing on a kernel that is otherwise a pure copy.
//
// im2col has NO reduction, so ANY thread partition produces bit-identical
// output. The variant here gives each thread a CONTIGUOUS channel range
// [t*IC/nth, (t+1)*IC/nth), so a thread writes one contiguous
// (IC/nth)*KH*KW block per output pixel instead of scattering 36-byte pieces
// across a 9*IC-float row. Same bytes, same order per element, no shared line.
//
// This file reimplements BOTH loops rather than patching ggml, so the A/B is
// available before any numbered patch exists (iron rule #1: every ggml change
// must arrive as third_party/ggml-patches/NNNN-*.patch).
//
// Layout contract (iron rule #4, written BEFORE any comparison):
//   src1 {IW, IH, IC, N} ne0 fastest  <=> numpy (N, IC, IH, IW)
//   dst  {IC*KH*KW, OW, OH, N}        <=> numpy (N, OH, OW, IC*KH*KW)
//   element index inside a dst pixel row: iic*(KH*KW) + ikh*KW + ikw
//
// Bit-exactness anchor: the strided variant IS the shipped kernel, so it is
// the reference; the contiguous variant must match it byte-for-byte on every
// shape (including the padded-border shapes, where the zero-fill branch fires).
//
// Build:
//   g++ -O3 -march=native -fopenmp -std=c++17 tests/im2col_cpu_bench.cpp \
//       -o /tmp/im2col_cpu_bench
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <random>
#include <chrono>
#include <algorithm>
#include <omp.h>

struct Case {
    const char * name;
    int64_t IW, IH, IC, N;
    int KW, KH;
    int s0, s1, p0, p1;   // stride / padding
};

// ---- the shipped kernel, verbatim in structure -----------------------------
static void im2col_strided(const float * src1, float * wdata,
                           const Case & c, int ith, int nth) {
    const int64_t N = c.N, IC = c.IC, IH = c.IH, IW = c.IW;
    const int64_t KH = c.KH, KW = c.KW;
    const int64_t OW = (IW + 2*c.p0 - KW)/c.s0 + 1;
    const int64_t OH = (IH + 2*c.p1 - KH)/c.s1 + 1;
    const int64_t ofs0 = IC*IH*IW;      // per-image stride (elements)
    const int64_t ofs1 = IH*IW;         // per-channel stride

    for (int64_t in = 0; in < N; in++) {
        for (int64_t ioh = 0; ioh < OH; ioh++) {
            for (int64_t iow = 0; iow < OW; iow++) {
                for (int64_t iic = ith; iic < IC; iic += nth) {
                    float * dst_data = wdata + (in*OH*OW + ioh*OW + iow)*(IC*KH*KW);
                    const float * src_data = src1 + in*ofs0 + iic*ofs1;
                    for (int64_t ikh = 0; ikh < KH; ikh++) {
                        for (int64_t ikw = 0; ikw < KW; ikw++) {
                            const int64_t iiw = iow*c.s0 + ikw - c.p0;
                            const int64_t iih = ioh*c.s1 + ikh - c.p1;
                            if (iih < 0 || iih >= IH || iiw < 0 || iiw >= IW) {
                                dst_data[iic*(KH*KW) + ikh*KW + ikw] = 0;
                            } else {
                                dst_data[iic*(KH*KW) + ikh*KW + ikw] =
                                    src_data[iih*IW + iiw];
                            }
                        }
                    }
                }
            }
        }
    }
}

// ---- the candidate: contiguous channel block per thread --------------------
// Same bytes, same per-element order; only the thread->channel map changes.
static void im2col_blocked(const float * src1, float * wdata,
                           const Case & c, int ith, int nth) {
    const int64_t N = c.N, IC = c.IC, IH = c.IH, IW = c.IW;
    const int64_t KH = c.KH, KW = c.KW;
    const int64_t OW = (IW + 2*c.p0 - KW)/c.s0 + 1;
    const int64_t OH = (IH + 2*c.p1 - KH)/c.s1 + 1;
    const int64_t ofs0 = IC*IH*IW;
    const int64_t ofs1 = IH*IW;

    // balanced contiguous split; remainder goes to the low threads
    const int64_t base = IC / nth;
    const int64_t rem  = IC % nth;
    const int64_t iic0 = ith*base + std::min<int64_t>(ith, rem);
    const int64_t iic1 = iic0 + base + (ith < rem ? 1 : 0);

    for (int64_t in = 0; in < N; in++) {
        for (int64_t ioh = 0; ioh < OH; ioh++) {
            for (int64_t iow = 0; iow < OW; iow++) {
                float * dst_row = wdata + (in*OH*OW + ioh*OW + iow)*(IC*KH*KW);
                for (int64_t iic = iic0; iic < iic1; iic++) {
                    float * dst_data = dst_row + iic*(KH*KW);
                    const float * src_data = src1 + in*ofs0 + iic*ofs1;
                    for (int64_t ikh = 0; ikh < KH; ikh++) {
                        for (int64_t ikw = 0; ikw < KW; ikw++) {
                            const int64_t iiw = iow*c.s0 + ikw - c.p0;
                            const int64_t iih = ioh*c.s1 + ikh - c.p1;
                            if (iih < 0 || iih >= IH || iiw < 0 || iiw >= IW) {
                                dst_data[ikh*KW + ikw] = 0;
                            } else {
                                dst_data[ikh*KW + ikw] = src_data[iih*IW + iiw];
                            }
                        }
                    }
                }
            }
        }
    }
}

static double time_ms(const Case & c, bool blocked, const float * src1,
                      float * wdata, int nth, int reps) {
    double best = 1e30;
    for (int r = 0; r < reps; r++) {
        auto t0 = std::chrono::steady_clock::now();
        #pragma omp parallel num_threads(nth)
        {
            const int ith = omp_get_thread_num();
            if (blocked) im2col_blocked(src1, wdata, c, ith, nth);
            else         im2col_strided(src1, wdata, c, ith, nth);
        }
        auto t1 = std::chrono::steady_clock::now();
        best = std::min(best,
            std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return best;
}

int main(int argc, char ** argv) {
    const int nth = argc > 1 ? atoi(argv[1]) : omp_get_max_threads();
    const int reps = argc > 2 ? atoi(argv[2]) : 5;

    // moge3 ConvStack-representative 3x3 s1 p1 res-block convs at the neck /
    // head pyramid levels (37 -> 74 -> 148 -> 296 -> 592), plus the 1x1
    // projections and a strided case so the zero-fill border branch is covered.
    const Case cases[] = {
        {"3x3 s1p1 {74,74,256,1}",   74,  74, 256, 1, 3, 3, 1, 1, 1, 1},
        {"3x3 s1p1 {148,148,128,1}",148, 148, 128, 1, 3, 3, 1, 1, 1, 1},
        {"3x3 s1p1 {296,296,64,1}", 296, 296,  64, 1, 3, 3, 1, 1, 1, 1},
        {"3x3 s1p1 {592,592,32,1}", 592, 592,  32, 1, 3, 3, 1, 1, 1, 1},
        {"3x3 s1p1 {37,37,1024,1}",  37,  37,1024, 1, 3, 3, 1, 1, 1, 1},
        {"1x1 s1p0 {592,592,32,1}", 592, 592,  32, 1, 1, 1, 1, 1, 0, 0},
        {"3x3 s2p1 {64,64,8,2}",     64,  64,   8, 2, 3, 3, 2, 2, 1, 1},
    };

    printf("nth=%d reps=%d\n", nth, reps);
    printf("%-26s %10s %10s %8s %s\n",
           "case", "strided ms", "blocked ms", "speedup", "bit-exact");
    printf("%s\n", std::string(72, '-').c_str());

    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 3.0f);

    double tot_s = 0, tot_b = 0;
    int nfail = 0;
    for (const Case & c : cases) {
        const int64_t OW = (c.IW + 2*c.p0 - c.KW)/c.s0 + 1;
        const int64_t OH = (c.IH + 2*c.p1 - c.KH)/c.s1 + 1;
        const int64_t nsrc = c.IW*c.IH*c.IC*c.N;
        const int64_t ndst = c.IC*c.KH*c.KW*OW*OH*c.N;

        std::vector<float> src(nsrc);
        for (int64_t i = 0; i < nsrc; i++) src[i] = nd(rng);
        std::vector<float> out_s(ndst, -1.0f), out_b(ndst, -2.0f);

        // reference fill (strided), then candidate fill (blocked)
        #pragma omp parallel num_threads(nth)
        { im2col_strided(src.data(), out_s.data(), c, omp_get_thread_num(), nth); }
        #pragma omp parallel num_threads(nth)
        { im2col_blocked(src.data(), out_b.data(), c, omp_get_thread_num(), nth); }

        const bool exact = memcmp(out_s.data(), out_b.data(),
                                  ndst*sizeof(float)) == 0;
        if (!exact) nfail++;

        // warm both paths once before timing
        time_ms(c, false, src.data(), out_s.data(), nth, 1);
        time_ms(c, true,  src.data(), out_b.data(), nth, 1);

        const double ts = time_ms(c, false, src.data(), out_s.data(), nth, reps);
        const double tb = time_ms(c, true,  src.data(), out_b.data(), nth, reps);
        tot_s += ts; tot_b += tb;

        printf("%-26s %10.2f %10.2f %7.2fx %s\n",
               c.name, ts, tb, ts/tb, exact ? "yes" : "NO");
    }
    printf("%s\n", std::string(72, '-').c_str());
    printf("%-26s %10.2f %10.2f %7.2fx\n",
           "TOTAL", tot_s, tot_b, tot_s/tot_b);
    printf("\nbit-exact failures: %d  -> %s\n", nfail,
           nfail == 0 ? "PASS (candidate is byte-identical to the shipped kernel)"
                      : "FAIL");
    return nfail == 0 ? 0 : 1;
}
