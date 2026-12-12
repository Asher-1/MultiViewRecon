// moge2/moge3 CPU-backend op microbench for the 2026-12-10b CPU gap.
//
// WHY: the shipped CPU arm is 0.61-0.66x of official torch CPU (moge3 cpp
// 2653.6 ms p50 vs torch 1672.99 ms min; moge2 2342.0 vs 1554.22). Unlike the
// Vulkan gap this has NEVER been attributed per op, and a whole-graph ratio
// says nothing about which op is responsible (AGENTS.md pitfall #50: a profile
// share is a hypothesis, not a lever).
//
// WHAT IS MEASURED, on the REAL shapes from
// `vggt-cli --dot /tmp/moge3_post0009.dot` and the perf-logger rows of
// `benchmarks/results/moge3/vk_profile_moge3_post0009_2026-12-10.txt`:
//   A  MUL_MAT encoder linears, F32 x F32. This is what the CPU backend runs:
//      `f16_native_prefixes()` is gated on CUDA/Vulkan, and `lin()` casts an
//      F16 weight to F32 on CPU, so every encoder linear is a plain SGEMM.
//   B  The same shapes at q8_0 weights, i.e. what the CPU backend would run if
//      `cpu_dequant_prefixes()` did NOT stage the encoder as F32. The hook
//      exists because the quantized vec_dot rounds the ACTIVATION too; this
//      section measures what that costs in TIME, which is the number the
//      staging decision traded away.
//   C  IM2COL at the four real ConvStack shapes, F32 dst (what CPU runs; the
//      F16 im2col island is CUDA/Vulkan only). Measured as a SAME-PROCESS
//      two-arm A/B on ggml patch 0010's control variable
//      MAPGGML_NO_CPU_IM2COL_ROWSPLIT (set = upstream IC split, unset = the
//      shipped output-row split), alternating arms inside one process, plus a
//      byte-level readback of both arms' dst to prove bit-exactness.
//   D  A pure-SGEMM roofline probe at a shape far larger than L2, so the
//      numbers in A can be read against the machine's actual F32 peak instead
//      of against a guess.
//   E  The ops the 2026-12-11 CPU attribution actually points at, on their REAL
//      shapes and node counts (perf: tinyBLAS 62.0% of the CPU samples, IM2COL
//      12.1%, FLASH_ATTN 8.4%, CONCAT 3.9%, GELU/RELU 3.0%):
//        E1 the conv-path GEMMs (im2col dst x weight). Section A covers only
//           the ENCODER linears, so the whole conv path had never been
//           measured on the CPU side.
//        E2 the replicate-pad chain the CPU backend runs (4 conts + 4 concats
//           per site, 46 sites) against ONE ggml_pad_ext of the same dst. The
//           CPU is the only backend without a replicate pad kernel: CUDA has
//           patch 0004, Vulkan patch 0009, and the builder falls back to the
//           chain (src/vggt_graph.cpp pad_replicate_moge). The pad arm here is
//           ZERO-mode, not replicate — the traffic is identical, so it bounds
//           what a CPU replicate kernel can win.
//        E3 GELU_ERF on the fc1 output (24 nodes), which perf puts at 79 ms of
//           the 2631 ms iteration against torch's 17 ms for the same op.
//
// LAYOUT (iron rule #4): ggml ne[] with ne[0] FASTEST. ggml_mul_mat(a, b) has
// a = {k, m}, b = {k, n}, dst = {m, n}; the perf-logger prints m = dst->ne[0],
// n = dst->ne[1], k = src1->ne[0] and tags src0's type.
//
// The thread count is printed: ggml-cpu's SGEMM is OpenMP-parallel and the
// ratio against torch depends on it, so a bench that does not state it is not
// reproducible.
#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

struct Built {
    ggml_context*  ctx   = nullptr;
    ggml_cgraph*   gf    = nullptr;
    ggml_tensor*   y     = nullptr;
    ggml_gallocr_t alloc = nullptr;
    std::vector<ggml_tensor*> leaves;
    std::vector<ggml_backend_buffer_t> bufs;
};

static void fill_det(ggml_tensor* t) {
    const size_t n = ggml_nelements(t);
    if (t->type == GGML_TYPE_F32) {
        std::vector<float> h(n);
        for (size_t i = 0; i < n; i++)
            h[i] = (float)((i * 2654435761u) % 1000) / 500.0f - 1.0f;
        ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
    } else if (t->type == GGML_TYPE_Q8_0) {
        // ggml_quantize_chunk(type, src, dst, start, nrows, n_per_row, imatrix):
        // a q8_0 weight is {k, m}, so there are m ROWS of k elements each — the
        // first attempt passed n_elements as nrows and segfaulted on the
        // oversized row stride.
        const int64_t k = t->ne[0];
        const int64_t m = t->ne[1];
        const size_t n = ggml_nelements(t);
        std::vector<float> h(n);
        for (size_t i = 0; i < n; i++)
            h[i] = (float)((i * 2654435761u) % 1000) / 500.0f - 1.0f;
        std::vector<char> q(ggml_nbytes(t));
        ggml_quantize_chunk(t->type, h.data(), q.data(), 0, m, k, nullptr);
        ggml_backend_tensor_set(t, q.data(), 0, ggml_nbytes(t));
    } else {
        fprintf(stderr, "fill_det: unhandled type %s\n", ggml_type_name(t->type));
        exit(1);
    }
}

// Same external-leaf discipline as tests/vk_ops_bench.cpp: gallocr reuses
// INPUT-flagged leaf buffers after their last consumer (pitfall #16) and this
// bench computes the same graph N times.
static Built build(ggml_backend_t be, size_t n_tensors,
                   const std::function<ggml_tensor*(ggml_context*, std::vector<ggml_tensor*>&)>& f) {
    Built b;
    ggml_init_params ip = {ggml_tensor_overhead() * n_tensors + ggml_graph_overhead(),
                           nullptr, true};
    b.ctx = ggml_init(ip);
    b.y = f(b.ctx, b.leaves);
    ggml_set_output(b.y);
    b.gf = ggml_new_graph(b.ctx);
    ggml_build_forward_expand(b.gf, b.y);
    for (ggml_tensor* t : b.leaves) {
        ggml_set_input(t);
        ggml_backend_buffer_t buf = ggml_backend_alloc_buffer(be, ggml_nbytes(t));
        ggml_backend_tensor_alloc(buf, t, ggml_backend_buffer_get_base(buf));
        b.bufs.push_back(buf);
        fill_det(t);
    }
    b.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    ggml_gallocr_alloc_graph(b.alloc, b.gf);
    return b;
}

static void destroy(Built& b) {
    ggml_gallocr_free(b.alloc);
    for (ggml_backend_buffer_t buf : b.bufs) ggml_backend_buffer_free(buf);
    ggml_free(b.ctx);
}

static double run(ggml_backend_t be, Built& b, int warmup, int iters) {
    for (int i = 0; i < warmup; i++) ggml_backend_graph_compute(be, b.gf);
    std::vector<double> ms;
    for (int i = 0; i < iters; i++) {
        auto t0 = std::chrono::steady_clock::now();
        ggml_backend_graph_compute(be, b.gf);
        auto t1 = std::chrono::steady_clock::now();
        ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    return ms.front();
}

// Same-process arm switch for ggml patch 0010. `off` = true sets the control
// variable (upstream IC split); false UNSETS it (pitfall #30c: getenv() !=
// nullptr counts as SET even for an empty string, so the ON arm must unset).
static void set_rowsplit_off(bool off) {
    if (off) {
        setenv("MAPGGML_NO_CPU_IM2COL_ROWSPLIT", "1", 1);
    } else {
        unsetenv("MAPGGML_NO_CPU_IM2COL_ROWSPLIT");
    }
}

static std::vector<char> readback_bytes(ggml_tensor* t) {
    std::vector<char> h(ggml_nbytes(t));
    ggml_backend_tensor_get(t, h.data(), 0, h.size());
    return h;
}

// Same-process arm switch for ggml patch 0011's in-kernel control variable.
// `generic` = true sets it (clamped per-element loop); false UNSETS it (the
// shipped row-copy path). getenv() != nullptr counts as SET even for an empty
// string, so the shipped arm must unset (pitfall #30c).
static void set_padrep_generic(bool generic) {
    if (generic) {
        setenv("MAPGGML_NO_CPU_PAD_REPLICATE", "1", 1);
    } else {
        unsetenv("MAPGGML_NO_CPU_PAD_REPLICATE");
    }
}

// Same-process arm switch for ggml patch 0013's control variable.
// `off` = true sets it (upstream permute + per-element vec_dot + scatter-add);
// false UNSETS it (the repack + tinyBLAS GEMM + phase-scatter path).
// getenv() != nullptr counts as SET even for an empty string, so the ON arm
// must UNSET the variable (pitfall #30c).
static void set_convt_gemm_off(bool off) {
    if (off) {
        setenv("MAPGGML_NO_CPU_CONVT_GEMM", "1", 1);
    } else {
        unsetenv("MAPGGML_NO_CPU_CONVT_GEMM");
    }
}

int main(int argc, char** argv) {
    const char* only = argc > 1 ? argv[1] : "ABCDEFG";
    const int warmup = 2, iters = 7;

    ggml_backend_t be = ggml_backend_cpu_init();
    if (!be) { fprintf(stderr, "cpu backend init failed\n"); return 1; }
    const int nthreads = (int)std::thread::hardware_concurrency();
    ggml_backend_cpu_set_n_threads(be, nthreads);
    printf("backend: %s  threads: %d (hardware_concurrency, the same default\n"
           "         src/backend.cpp set_cpu_threads() uses)\n",
           ggml_backend_name(be), nthreads);
    printf("warmup %d / iters %d, min-of-N (a CPU min gets WORSE with more\n"
           "         repeats: a 2.6 s iteration thermally throttles the i9-14900K)\n",
           warmup, iters);

    // ---------------- A/B: encoder linears ----------------
    if (strchr(only, 'A') || strchr(only, 'B')) {
        printf("\n[A/B] MUL_MAT encoder linears: F32 weights (what CPU runs) vs q8_0\n");
        printf("    %-20s %4s %10s %10s %9s %9s %9s\n", "src0{k,m}x src1{k,n}",
               "cnt", "f32 ms", "q8_0 ms", "f32 GF", "q8 GF", "q8/f32");
        struct LShape { int k; int m; int n; int count; const char* tag; };
        const LShape ls[] = {
            {1024, 1024, 1370, 96, "qkv/proj 1024x1024"},
            {4096, 1024, 1370, 24, "fc1 4096->1024"},
            {1024, 4096, 1370, 24, "fc2 1024->4096"},
            {1024, 1369, 1024,  4, "neck 1024x1369"},
        };
        double tot32 = 0, totq = 0;
        for (const auto& s : ls) {
            const int64_t k = s.k, m = s.m, n = s.n;
            Built b32 = build(be, 8, [&](ggml_context* ctx, std::vector<ggml_tensor*>& lv) {
                ggml_tensor* w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
                ggml_tensor* a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
                lv.push_back(w); lv.push_back(a);
                return ggml_mul_mat(ctx, w, a);
            });
            Built bq = build(be, 8, [&](ggml_context* ctx, std::vector<ggml_tensor*>& lv) {
                ggml_tensor* w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, m);
                ggml_tensor* a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
                lv.push_back(w); lv.push_back(a);
                return ggml_mul_mat(ctx, w, a);
            });
            const double t32 = run(be, b32, warmup, iters);
            const double tq  = run(be, bq,  warmup, iters);
            const double flops = 2.0 * (double)k * m * n;
            printf("    %-20s %4d %9.2fms %9.2fms %8.1f %8.1f %8.2fx\n",
                   s.tag, s.count, t32, tq,
                   flops / (t32 / 1e3) / 1e9, flops / (tq / 1e3) / 1e9, tq / t32);
            tot32 += t32 * s.count;
            totq  += tq  * s.count;
            destroy(b32); destroy(bq);
        }
        printf("    weighted by the real node counts (96/24/24/4):\n");
        printf("      F32 weights   %9.2f ms   <- what the CPU backend runs today\n", tot32);
        printf("      q8_0 weights  %9.2f ms   (%.2fx)\n", totq, totq / tot32);
    }

    // ---------------- C: IM2COL, same-process two-arm A/B ----------------
    if (strchr(only, 'C')) {
        printf("\n[C] IM2COL 3x3 ConvStack shapes, F32 dst (what CPU runs)\n");
        printf("    SAME-PROCESS two-arm A/B on patch 0010's control variable:\n");
        printf("      OFF = MAPGGML_NO_CPU_IM2COL_ROWSPLIT=1 (upstream IC split)\n");
        printf("      ON  = variable UNSET            (shipped output-row split)\n");
        printf("    %-14s %4s %10s %10s %8s %9s %8s\n",
               "shape", "cnt", "OFF ms", "ON ms", "ratio", "ON GB/s", "bytes eq");
        struct ImShape { int OW; int IC; int count; const char* tag; };
        const ImShape is[] = {
            {592,  64,  4, "lvl0 592"},
            {296,  64, 14, "lvl1 296"},
            {148, 128, 14, "lvl2 148"},
            { 74, 256, 14, "lvl3  74"},
        };
        const int rounds = 3;
        double tot_off = 0, tot_on = 0;
        bool all_eq = true;
        for (const auto& s : is) {
            const int64_t OW = s.OW, OH = s.OW, IC = s.IC;
            const int64_t IW = OW + 2, IH = OH + 2;
            Built b = build(be, 16, [&](ggml_context* ctx, std::vector<ggml_tensor*>& lv) {
                ggml_tensor* a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 3, 3, IC, 1);
                ggml_tensor* c = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, IW, IH, IC, 1);
                lv.push_back(a); lv.push_back(c);
                return ggml_im2col(ctx, a, c, 1, 1, 0, 0, 1, 1, true, GGML_TYPE_F32);
            });

            // Alternate arms round by round so a thermal/co-tenant drift hits
            // both equally; min-of-N inside each arm.
            double best_off = 1e30, best_on = 1e30;
            std::vector<char> bytes_off, bytes_on;
            for (int r = 0; r < rounds; r++) {
                set_rowsplit_off(true);
                best_off = std::min(best_off, run(be, b, warmup, iters));
                bytes_off = readback_bytes(b.y);
                set_rowsplit_off(false);
                best_on = std::min(best_on, run(be, b, warmup, iters));
                bytes_on = readback_bytes(b.y);
            }
            const bool eq = bytes_off == bytes_on;
            all_eq = all_eq && eq;

            const size_t n_dst = (size_t)OW * OH * IC * 9;
            printf("    %-14s %4d %9.2fms %9.2fms %7.2fx %8.1f %8s\n",
                   s.tag, s.count, best_off, best_on, best_off / best_on,
                   (double)n_dst * 4 / (best_on / 1e3) / 1e9, eq ? "IDENT" : "DIFFER");
            tot_off += best_off * s.count;
            tot_on  += best_on  * s.count;
            destroy(b);
        }
        printf("    weighted (4/14/14/14): OFF %9.2f ms   ON %9.2f ms   %.2fx\n",
               tot_off, tot_on, tot_off / tot_on);
        printf("    bit-exactness (dst bytes OFF vs ON, all %d shapes): %s\n",
               (int)(sizeof(is) / sizeof(is[0])), all_eq ? "IDENTICAL" : "DIFFERENT");
        set_rowsplit_off(false);  // leave the process in the shipped state
    }

    // ---------------- D: SGEMM roofline ----------------
    if (strchr(only, 'D')) {
        printf("\n[D] SGEMM roofline probe (far larger than L2, so A is readable against it)\n");
        struct RShape { int k; int m; int n; const char* tag; };
        const RShape rs[] = {
            {4096, 4096, 4096, "4096^3"},
            {8192, 8192, 2048, "8192x8192x2048"},
        };
        for (const auto& s : rs) {
            const int64_t k = s.k, m = s.m, n = s.n;
            Built b = build(be, 8, [&](ggml_context* ctx, std::vector<ggml_tensor*>& lv) {
                ggml_tensor* w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
                ggml_tensor* a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
                lv.push_back(w); lv.push_back(a);
                return ggml_mul_mat(ctx, w, a);
            });
            const double t = run(be, b, 1, 3);
            const double flops = 2.0 * (double)k * m * n;
            printf("    %-18s %9.2f ms  => %8.1f GFLOP/s\n", s.tag, t,
                   flops / (t / 1e3) / 1e9);
            destroy(b);
        }
    }

    // ---------------- E: the ops the 2026-12-11 attribution points at -------
    if (strchr(only, 'E')) {
        // ---- E1: conv-path GEMMs (im2col dst {k,m} x weight {k,n}) ----
        printf("\n[E1] conv-path MUL_MAT, F32 x F32 (the CPU backend's conv = im2col + this GEMM)\n");
        printf("     %-26s %4s %10s %10s\n", "a{k,m} x b{k,n}", "cnt", "min ms", "GFLOP/s");
        struct CShape { int k; int m; int n; int count; const char* tag; };
        const CShape cs[] = {
            {1152,  21904, 128, 14, "3x3 lvl2 1152x21904x128"},
            { 576,  87616,  64, 14, "3x3 lvl1 576x87616x64"},
            {2304,   5476, 256, 14, "3x3 lvl3 2304x5476x256"},
            { 576, 350464,  32,  4, "3x3 lvl0 576x350464x32"},
            { 128,  21904, 128,  3, "1x1 lvl2 128x21904x128"},
            {  64,  87616,  64,  3, "1x1 lvl1 64x87616x64"},
            { 256,   5476, 256,  3, "1x1 lvl3 256x5476x256"},
            {  32, 350464,  32,  3, "1x1 lvl0 32x350464x32"},
        };
        double conv_gemm = 0;
        for (const auto& s : cs) {
            const int64_t k = s.k, m = s.m, n = s.n;
            Built b = build(be, 8, [&](ggml_context* ctx, std::vector<ggml_tensor*>& lv) {
                ggml_tensor* a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
                ggml_tensor* w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
                lv.push_back(a); lv.push_back(w);
                return ggml_mul_mat(ctx, a, w);
            });
            const double t = run(be, b, warmup, iters);
            const double flops = 2.0 * (double)k * m * n;
            printf("     %-26s %4d %9.2fms %10.1f\n", s.tag, s.count, t,
                   flops / (t / 1e3) / 1e9);
            conv_gemm += t * s.count;
            destroy(b);
        }
        printf("     weighted by the real node counts: %9.2f ms\n", conv_gemm);
        printf("     (torch spends 422.07 ms in aten::mkldnn_convolution + 31.18 ms in the\n");
        printf("      conv dispatchers for the SAME 73 convs, i.e. ~453 ms for what this\n");
        printf("      GEMM set plus IM2COL does here)\n");

        // ---- E2: replicate-pad chain vs one ggml_pad_ext ----
        printf("\n[E2] replicate pad: the CPU chain (4 cont + 4 concat) vs ONE ggml_pad_ext\n");
        printf("     pad arm is ZERO-mode (same dst bytes, same traffic) -- it BOUNDS the win\n");
        printf("     %-20s %4s %12s %12s %9s %10s\n",
               "src {W,H,C}", "cnt", "chain ms", "pad ms", "chain/pad", "dst MB");
        struct PShape { int W; int C; int count; const char* tag; };
        const PShape ps[] = {
            {592,  64,  4, "592x592x64"},
            {296,  64, 14, "296x296x64"},
            {148, 128, 14, "148x148x128"},
            { 74, 256, 14, "74x74x256"},
        };
        double chain_tot = 0, pad_tot = 0;
        for (const auto& s : ps) {
            const int64_t W = s.W, H = s.W, C = s.C;
            Built bc = build(be, 24, [&](ggml_context* ctx, std::vector<ggml_tensor*>& lv) {
                ggml_tensor* x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, W, H, C, 1);
                lv.push_back(x);
                // exactly src/vggt_graph.cpp pad_replicate_moge's CPU fallback
                ggml_tensor* left = ggml_cont(ctx, ggml_view_4d(
                    ctx, x, 1, H, C, 1, x->nb[1], x->nb[2], x->nb[3], 0));
                ggml_tensor* right = ggml_cont(ctx, ggml_view_4d(
                    ctx, x, 1, H, C, 1, x->nb[1], x->nb[2], x->nb[3],
                    (W - 1) * x->nb[0]));
                ggml_tensor* mid = ggml_concat(ctx, ggml_concat(ctx, left, x, 0),
                                               right, 0);
                ggml_tensor* top = ggml_cont(ctx, ggml_view_4d(
                    ctx, mid, W + 2, 1, C, 1, mid->nb[1], mid->nb[2], mid->nb[3], 0));
                ggml_tensor* bot = ggml_cont(ctx, ggml_view_4d(
                    ctx, mid, W + 2, 1, C, 1, mid->nb[1], mid->nb[2], mid->nb[3],
                    (size_t)(H - 1) * mid->nb[1]));
                return ggml_concat(ctx, ggml_concat(ctx, top, mid, 1), bot, 1);
            });
            Built bp = build(be, 8, [&](ggml_context* ctx, std::vector<ggml_tensor*>& lv) {
                ggml_tensor* x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, W, H, C, 1);
                lv.push_back(x);
                return ggml_pad_ext(ctx, x, 1, 1, 1, 1, 0, 0, 0, 0);
            });
            const double tc = run(be, bc, warmup, iters);
            const double tp = run(be, bp, warmup, iters);
            const double dst_mb = (double)(W + 2) * (H + 2) * C * 4 / 1048576.0;
            printf("     %-20s %4d %11.2fms %11.2fms %8.2fx %9.1f\n",
                   s.tag, s.count, tc, tp, tc / tp, dst_mb);
            chain_tot += tc * s.count;
            pad_tot  += tp * s.count;
            destroy(bc); destroy(bp);
        }
        printf("     weighted (4/14/14/14): chain %9.2f ms   pad %9.2f ms   %.2fx\n",
               chain_tot, pad_tot, chain_tot / pad_tot);
        printf("     -> a CPU replicate-pad kernel can remove at most %9.2f ms per\n",
               chain_tot - pad_tot);
        printf("        inference (the chain cost minus one kernel of the same traffic)\n");

        // ---- E3: GELU_ERF on the fc1 output ----
        printf("\n[E3] GELU_ERF on the fc1 output {4096,1370}, 24 nodes\n");
        {
            Built b = build(be, 8, [&](ggml_context* ctx, std::vector<ggml_tensor*>& lv) {
                ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 1370);
                lv.push_back(x);
                return ggml_gelu_erf(ctx, x);
            });
            const double t = run(be, b, warmup, iters);
            const double nel = 4096.0 * 1370.0;
            printf("     per node %8.2f ms   x24 = %8.2f ms   %.2f ns/element\n",
                   t, t * 24, t * 1e6 / nel);
            destroy(b);
        }

        // ---- E4: the conv-output permute+cont tail ----
        // conv_2d_f32 ends with ggml_cont(ggml_permute(r, 0,1,3,2)); the F16
        // path (conv_2d_p16_moge) replaces it with a reshape_4d when S == 1
        // because the flat layout is already the cont's output. The CPU runs
        // conv_2d_f32 everywhere, so it pays the copy: the dot census shows 62
        // conv-output permutes ({592,592,32}x8, {296,296,64}x18,
        // {148,148,128}x18, {74,74,256}x18) plus 4 x {37,37,1024} that the
        // Vulkan graph does not have.
        printf("\n[E4] conv-output tail: ggml_cont(ggml_permute(r,0,1,3,2)) vs reshape_4d\n");
        printf("     %-20s %4s %12s %12s %9s %10s\n",
               "out {W,H,C}", "cnt", "cont ms", "reshape ms", "cont/resh", "bytes eq");
        struct TShape { int W; int C; int count; const char* tag; };
        const TShape ts[] = {
            {592,  32,  8, "592x592x32"},
            {296,  64, 18, "296x296x64"},
            {148, 128, 18, "148x148x128"},
            { 74, 256, 18, "74x74x256"},
            { 37, 1024, 4, "37x37x1024"},
        };
        double cont_tot = 0, resh_tot = 0;
        bool tail_eq = true;
        for (const auto& s : ts) {
            const int64_t W = s.W, H = s.W, C = s.C;
            Built bc = build(be, 8, [&](ggml_context* ctx, std::vector<ggml_tensor*>& lv) {
                ggml_tensor* r = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W * H, C);
                lv.push_back(r);
                ggml_tensor* r4 = ggml_reshape_4d(ctx, r, W, H, 1, C);
                return ggml_cont(ctx, ggml_permute(ctx, r4, 0, 1, 3, 2));
            });
            Built br = build(be, 8, [&](ggml_context* ctx, std::vector<ggml_tensor*>& lv) {
                ggml_tensor* r = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W * H, C);
                lv.push_back(r);
                ggml_tensor* r4 = ggml_reshape_4d(ctx, r, W, H, 1, C);
                return ggml_reshape_4d(ctx, r4, W, H, C, 1);
            });
            const double tc = run(be, bc, warmup, iters);
            const double tr = run(be, br, warmup, iters);
            const bool eq = readback_bytes(bc.y) == readback_bytes(br.y);
            tail_eq = tail_eq && eq;
            printf("     %-20s %4d %11.2fms %11.2fms %8.2fx %10s\n",
                   s.tag, s.count, tc, tr, tc / tr, eq ? "IDENT" : "DIFFER");
            cont_tot += tc * s.count;
            resh_tot += tr * s.count;
            destroy(bc); destroy(br);
        }
        printf("     weighted (8/18/18/18/4): cont %9.2f ms   reshape %9.2f ms   %.2fx\n",
               cont_tot, resh_tot, cont_tot / resh_tot);
        printf("     -> the tail costs at most %9.2f ms per inference; dst bytes "
               "%s on all shapes\n", cont_tot - resh_tot,
               tail_eq ? "IDENTICAL" : "DIFFERENT");
    }

    // ---------------- F: the CPU replicate pad, same-process three-arm A/B ---
    if (strchr(only, 'F')) {
        printf("\n[F] ggml_pad_ext_replicate on the CPU backend (patch 0011)\n");
        printf("    SAME-PROCESS arms, alternating inside one loop:\n");
        printf("      chain   = the builder's old CPU fallback (4 cont + 4 concat)\n");
        printf("      pad     = ggml_pad_ext_replicate, row-copy path (shipped)\n");
        printf("      generic = same op, MAPGGML_NO_CPU_PAD_REPLICATE=1 (clamped loop)\n");
        printf("    %-16s %4s %10s %10s %10s %9s %9s\n",
               "src {W,H,C}", "cnt", "chain ms", "pad ms", "gen ms", "chain/pad", "bytes");
        struct FShape { int W; int C; int count; const char* tag; };
        const FShape fs[] = {
            {592,  64,  4, "592x592x64"},
            {296,  64, 14, "296x296x64"},
            {148, 128, 14, "148x148x128"},
            { 74, 256, 14, "74x74x256"},
        };
        const int rounds = 3;
        double chain_tot = 0, pad_tot = 0, gen_tot = 0;
        bool all_eq = true;
        for (const auto& s : fs) {
            const int64_t W = s.W, H = s.W, C = s.C;
            Built bc = build(be, 24, [&](ggml_context* ctx, std::vector<ggml_tensor*>& lv) {
                ggml_tensor* x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, W, H, C, 1);
                lv.push_back(x);
                ggml_tensor* left = ggml_cont(ctx, ggml_view_4d(
                    ctx, x, 1, H, C, 1, x->nb[1], x->nb[2], x->nb[3], 0));
                ggml_tensor* right = ggml_cont(ctx, ggml_view_4d(
                    ctx, x, 1, H, C, 1, x->nb[1], x->nb[2], x->nb[3], (W - 1) * x->nb[0]));
                ggml_tensor* mid = ggml_concat(ctx, ggml_concat(ctx, left, x, 0), right, 0);
                ggml_tensor* top = ggml_cont(ctx, ggml_view_4d(
                    ctx, mid, W + 2, 1, C, 1, mid->nb[1], mid->nb[2], mid->nb[3], 0));
                ggml_tensor* bot = ggml_cont(ctx, ggml_view_4d(
                    ctx, mid, W + 2, 1, C, 1, mid->nb[1], mid->nb[2], mid->nb[3],
                    (size_t)(H - 1) * mid->nb[1]));
                return ggml_concat(ctx, ggml_concat(ctx, top, mid, 1), bot, 1);
            });
            Built bp = build(be, 8, [&](ggml_context* ctx, std::vector<ggml_tensor*>& lv) {
                ggml_tensor* x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, W, H, C, 1);
                lv.push_back(x);
                return ggml_pad_ext_replicate(ctx, x, 1, 1, 1, 1, 0, 0, 0, 0);
            });

            double best_chain = 1e30, best_pad = 1e30, best_gen = 1e30;
            std::vector<char> bytes_chain, bytes_pad, bytes_gen;
            for (int r = 0; r < rounds; r++) {
                best_chain = std::min(best_chain, run(be, bc, warmup, iters));
                bytes_chain = readback_bytes(bc.y);
                set_padrep_generic(true);
                best_gen = std::min(best_gen, run(be, bp, warmup, iters));
                bytes_gen = readback_bytes(bp.y);
                set_padrep_generic(false);
                best_pad = std::min(best_pad, run(be, bp, warmup, iters));
                bytes_pad = readback_bytes(bp.y);
            }
            const bool eq = bytes_chain == bytes_pad && bytes_pad == bytes_gen;
            all_eq = all_eq && eq;
            printf("     %-16s %4d %9.2fms %9.2fms %9.2fms %8.2fx %9s\n",
                   s.tag, s.count, best_chain, best_pad, best_gen,
                   best_chain / best_pad, eq ? "IDENT" : "DIFFER");
            chain_tot += best_chain * s.count;
            pad_tot   += best_pad   * s.count;
            gen_tot   += best_gen   * s.count;
            destroy(bc); destroy(bp);
        }
        printf("     weighted (4/14/14/14): chain %9.2f ms  pad %9.2f ms  generic %9.2f ms\n",
               chain_tot, pad_tot, gen_tot);
        printf("     chain/pad %.2fx   generic/pad %.2fx\n",
               chain_tot / pad_tot, gen_tot / pad_tot);
        printf("     dst bytes chain vs pad vs generic, all %d shapes: %s\n",
               (int)(sizeof(fs) / sizeof(fs[0])), all_eq ? "IDENTICAL" : "DIFFERENT");
        set_padrep_generic(false);
    }

    // ---------------- G: CONV_TRANSPOSE_2D k==s==2 --------------------------
    if (strchr(only, 'G')) {
        printf("\n[G] CONV_TRANSPOSE_2D k==s==2, the three REAL moge3 shapes\n");
        printf("    ggml_conv_transpose_2d_p0(kernel{2,2,Cout,Cin}, in{IW,IH,Cin}, 2)\n");
        printf("    SAME-PROCESS two-arm A/B on patch 0013's control variable:\n");
        printf("      OFF = MAPGGML_NO_CPU_CONVT_GEMM=1 (upstream: serial permutes +\n");
        printf("            memset + per-(Cout,pixel,tap) vec_dot + strided scatter-add)\n");
        printf("      ON  = variable UNSET              (repack + tinyBLAS GEMM +\n");
        printf("            phase scatter)\n");
        printf("    %-28s %4s %10s %10s %8s %9s %9s\n",
               "in -> out", "cnt", "OFF ms", "ON ms", "OFF/ON", "ON GF/s", "bytes");
        struct GShape { int IW; int Cin; int Cout; int count; const char* tag; };
        const GShape gs[] = {
            { 37, 1024, 256, 4, "37x37x1024 -> 74x74x256"},
            {148,  128,  64, 4, "148x148x128 -> 296x296x64"},
            { 74,  256, 128, 4, "74x74x256 -> 148x148x128"},
        };
        const int rounds = 3;
        double tot_off = 0, tot_on = 0;
        bool all_eq = true;
        for (const auto& s : gs) {
            const int64_t IW = s.IW, IH = s.IW, Cin = s.Cin, Cout = s.Cout;
            Built b = build(be, 8, [&](ggml_context* ctx, std::vector<ggml_tensor*>& lv) {
                ggml_tensor* k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 2, Cout, Cin);
                ggml_tensor* x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, IW, IH, Cin, 1);
                lv.push_back(k); lv.push_back(x);
                return ggml_conv_transpose_2d_p0(ctx, k, x, 2);
            });

            double best_off = 1e30, best_on = 1e30;
            std::vector<char> bytes_off, bytes_on;
            for (int r = 0; r < rounds; r++) {
                set_convt_gemm_off(true);
                best_off = std::min(best_off, run(be, b, warmup, iters));
                bytes_off = readback_bytes(b.y);
                set_convt_gemm_off(false);
                best_on = std::min(best_on, run(be, b, warmup, iters));
                bytes_on = readback_bytes(b.y);
            }
            const bool eq = bytes_off == bytes_on;
            all_eq = all_eq && eq;

            // the two arms do NOT sum in the same order (tinyBLAS vector
            // accumulators over k in KN=8 chunks vs ggml_vec_dot_f32), so the
            // dst is expected to differ in the last bits. Quantify it: the gate
            // is the arbiter, but a max_abs of 1e-5 is a different story from
            // 1e-1, and "DIFFERENT" alone says nothing.
            //
            // A per-element relative error is meaningless here: a 1024-term
            // inner product that cancels to ~1e-6 has a huge rel error for a
            // 1e-9 absolute rounding difference. So report max_abs, the same
            // max_abs normalised by the tensor's own max magnitude, and the
            // MEDIAN relative error over the elements that are not ~0 (the
            // statistic the gate itself uses).
            double max_abs = 0.0, max_mag = 0.0;
            std::vector<double> rels;
            {
                const size_t n = bytes_off.size() / sizeof(float);
                const float * fo = (const float *) bytes_off.data();
                const float * fn = (const float *) bytes_on.data();
                rels.reserve(n);
                for (size_t i = 0; i < n; i++) {
                    const double d = std::fabs((double) fo[i] - (double) fn[i]);
                    const double a = std::fabs((double) fo[i]);
                    if (d > max_abs) max_abs = d;
                    if (a > max_mag) max_mag = a;
                    if (a > 1e-3) rels.push_back(d / a);
                }
                std::sort(rels.begin(), rels.end());
            }
            const double med_rel = rels.empty() ? 0.0 : rels[rels.size() / 2];

            const double flops = 2.0 * (double)Cin * Cout * 4.0 * IW * IH;
            printf("    %-28s %4d %9.2fms %9.2fms %7.2fx %8.1f %9s\n",
                   s.tag, s.count, best_off, best_on, best_off / best_on,
                   flops / (best_on / 1e3) / 1e9, eq ? "IDENT" : "DIFFER");
            printf("    %-28s      max_abs %.3e  max_abs/max|off| %.3e  "
                   "median rel %.3e  (%zu dst floats)\n",
                   "", max_abs, max_mag > 0 ? max_abs / max_mag : 0.0, med_rel,
                   bytes_off.size() / sizeof(float));
            tot_off += best_off * s.count;
            tot_on  += best_on  * s.count;
            destroy(b);
        }
        printf("    weighted (4/4/4): OFF %9.2f ms   ON %9.2f ms   %.2fx\n",
               tot_off, tot_on, tot_off / tot_on);
        printf("    dst bytes OFF vs ON, all %d shapes: %s\n",
               (int)(sizeof(gs) / sizeof(gs[0])), all_eq ? "IDENTICAL" : "DIFFERENT");
        printf("    (torch spends 56.47 ms on the SAME 12 calls, 24 threads, mkldnn:\n");
        printf("     benchmarks/results/moge3/vk0012_ab/torch_convt_shapes_2026-12-12.txt)\n");
        set_convt_gemm_off(false);
    }

    ggml_backend_free(be);
    return 0;
}
