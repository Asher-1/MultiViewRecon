// tests/mb_protocol_bench.cpp — WHY the microbench protocol disagrees with
// the in-situ device timestamps, isolated as a 2x2.
//
// The disagreement being resolved: RESULTS.md 19.5 (microbench, L2-warm,
// production CUDA arm) puts the moge2/moge3 encoder linears at Vulkan/CUDA
// 1.348x, while the patch-0016 in-situ device timestamps (quiet GPU, 22.17)
// measure the SAME nodes at 1.548x over 144 boundaries — a 1.148x
// under-statement of the gap, which is what sent every optimisation round to
// the wrong families.
//
// Two candidate mechanisms, and the existing sections cannot separate them:
//   (1) CONCURRENCY — build_multi() puts n_rep INDEPENDENT copies of the op in
//       one graph. Independent GEMMs have no dependency, so the backend can
//       overlap them and the per-op time (total / n_rep) is an amortised
//       THROUGHPUT number. In the real graph the 120 dst={1024,1370} GEMMs sit
//       on a serial dependency chain (each one's src1 is the previous one's
//       output through a norm), so no overlap is possible.
//   (2) CACHE — with n_rep=8 the qkv/proj working set is 8x2.1 MB weights +
//       8x5.6 MB activations = 61.7 MB, INSIDE the 4090's 72 MB L2. The real
//       graph's 147 F16 linears total 604 MB of weights (8.4x L2), each read
//       exactly once per inference, so they are 100 % DRAM.
//
// AGENTS.md pitfall #65 already records (2) but RESULTS.md 19.5 then concluded
// that the UN-flushed state is the one that models the real graph, on the
// grounds that "the real graph's ops consume data the previous op just
// produced". That reasoning covers the ACTIVATION only: it says nothing about
// the weights, whose reuse the n_rep copies invent and production never has.
//
// This bench measures all four cells, same binary, same process, same shapes,
// so the two mechanisms are separated instead of argued about.
//
// Build (tests-only, nothing in src/ or third_party/ggml is touched):
//   g++ -O2 -std=c++17 tests/mb_protocol_bench.cpp -o /tmp/mb_protocol_bench \
//       -Ithird_party/ggml/include -Lbuild-vulkan/lib -lggml -lggml-base \
//       -Wl,-rpath,$PWD/build-vulkan/lib
//   (build-cuda/lib supplies libggml-cuda.so; add it to -L and -rpath too.)
//
// The reported number to compare against is the in-situ per-node device time
// for dst={1024,1370}, k=1024: CUDA 32 us, Vulkan 49 us (22.17, quiet GPU).

#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-cuda.h>
#include <ggml-vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

struct Built {
    ggml_context* ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_cgraph* gf = nullptr;
    ggml_tensor* y = nullptr;
    std::vector<ggml_tensor*> leaves;
};

static void fill_det(ggml_tensor* t) {
    const size_t n = ggml_nelements(t);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = (float)(((i * 2654435761u) >> 8) % 1000) / 1000.0f - 0.5f;
    }
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, v.data(), 0, n * sizeof(float));
    } else {
        std::vector<ggml_fp16_t> h(n);
        ggml_fp32_to_fp16_row(v.data(), h.data(), (int)n);
        ggml_backend_tensor_set(t, h.data(), 0, n * sizeof(ggml_fp16_t));
    }
}

// A 256 MB add that is computed UNTIMED before every timed iteration, so the
// op under test starts from a cold L2 (same helper as vk_ops_bench.cpp).
struct Flush {
    ggml_context* ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_cgraph* gf = nullptr;
    ggml_tensor* a = nullptr;
    ggml_tensor* b = nullptr;
};

static Flush build_flush(ggml_backend_t be) {
    Flush f;
    const size_t n = 64ull * 1024 * 1024; // 256 MB of f32
    ggml_init_params ip = {64u * 1024 * 1024, nullptr, true};
    f.ctx = ggml_init(ip);
    f.a = ggml_new_tensor_1d(f.ctx, GGML_TYPE_F32, (int64_t)n);
    f.b = ggml_new_tensor_1d(f.ctx, GGML_TYPE_F32, (int64_t)n);
    f.gf = ggml_new_graph(f.ctx);
    ggml_build_forward_expand(f.gf, ggml_add(f.ctx, f.a, f.b));
    f.buf = ggml_backend_alloc_ctx_tensors(f.ctx, be);
    fill_det(f.a);
    fill_det(f.b);
    return f;
}

static void destroy_flush(Flush& f) {
    ggml_backend_buffer_free(f.buf);
    ggml_free(f.ctx);
}

// Build the qkv/proj family n_rep times, with a selectable dependency topology.
//   independent: every GEMM has its own F32 activation leaf -> n_rep-way
//                concurrency, which production never has.
//   chained:     GEMM i's src1 is GEMM i-1's dst  -> zero concurrency, which
//                production also never has.
//   grouped:     GEMMs are grouped; inside a group they SHARE one activation
//                (so the group is concurrent), and each group's src1 is the
//                previous group's dst (so groups are serial). This is the REAL
//                moge block topology: q/k/v read the same LayerNorm output and
//                can overlap, proj reads the attention output, and every block
//                is serial against the previous block.
// All three carry the SAME bytes, so the only variable is the dependency graph.
static Built build_family(ggml_backend_t be, int n_rep, int topo, bool acc32) {
    Built r;
    const int k = 1024, m = 1024, n = 1370;
    // ggml_graph_overhead() dominates here (it reserves the whole node/hash
    // table), so an overhead-derived size leaves almost nothing for tensors;
    // a flat 64 MB is simpler and still tiny next to the buffers.
    ggml_init_params ip = {64u * 1024 * 1024, nullptr, true};
    r.ctx = ggml_init(ip);
    r.gf = ggml_new_graph(r.ctx);
    const int group = (topo == 2) ? 4 : 1;
    ggml_tensor* prev = nullptr;
    ggml_tensor* shared = nullptr;
    for (int i = 0; i < n_rep; ++i) {
        ggml_tensor* w = ggml_new_tensor_2d(r.ctx, GGML_TYPE_F16, k, m);
        r.leaves.push_back(w);
        ggml_tensor* act;
        if (topo == 0) {
            act = ggml_new_tensor_2d(r.ctx, GGML_TYPE_F32, k, n);
            r.leaves.push_back(act);
        } else if (topo == 1) {
            act = prev ? prev
                       : ggml_new_tensor_2d(r.ctx, GGML_TYPE_F32, k, n);
            if (!prev) r.leaves.push_back(act);
        } else {
            if (i % group == 0) {
                shared = prev ? prev
                              : ggml_new_tensor_2d(r.ctx, GGML_TYPE_F32, k, n);
                if (!prev) r.leaves.push_back(shared);
            }
            act = shared;
        }
        ggml_tensor* y = ggml_mul_mat(r.ctx, w, act);
        if (acc32) ggml_prec_set_acc(y, GGML_PREC_F32);
        prev = y;
    }
    r.y = prev;
    ggml_build_forward_expand(r.gf, r.y);
    r.buf = ggml_backend_alloc_ctx_tensors(r.ctx, be);
    for (ggml_tensor* t : r.leaves) fill_det(t);
    return r;
}

static void destroy(Built& b) {
    ggml_backend_buffer_free(b.buf);
    ggml_free(b.ctx);
}

// min over `iters` of the graph wall time, optionally preceded by an untimed
// L2 flush. Returns the per-op time (total / n_rep) in ms.
static double run(ggml_backend_t be, Built& b, Flush* fl, int n_rep,
                  int warmup, int iters, double* p50_out) {
    std::vector<double> ts;
    for (int i = 0; i < warmup + iters; ++i) {
        if (fl) ggml_backend_graph_compute(be, fl->gf);
        ggml_backend_synchronize(be);
        const double t0 = now_ms();
        ggml_backend_graph_compute(be, b.gf);
        ggml_backend_synchronize(be);
        const double t1 = now_ms();
        if (i >= warmup) ts.push_back((t1 - t0) / n_rep);
    }
    std::sort(ts.begin(), ts.end());
    if (p50_out) *p50_out = ts[ts.size() / 2];
    return ts[0];
}

int main(int argc, char** argv) {
    int n_rep = 8, warmup = 3, iters = 15;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--n-rep" && i + 1 < argc) n_rep = atoi(argv[++i]);
        if (a == "--iters" && i + 1 < argc) iters = atoi(argv[++i]);
    }

    // PRODUCTION KNOBS, or this bench measures a configuration production never
    // runs (AGENTS.md pitfall #58): src/backend.cpp's apply_vulkan_default_knobs()
    // setenvs GGML_VK_DISABLE_COOPMAT2 for the moge fleet, and calling
    // ggml_backend_vk_init() directly does NOT inherit it — the device line
    // below must say KHR_coopmat, not NV_coopmat2. MAPGGML_F16_GEMM_ACC32 is
    // the CUDA half of the same lever (configure_backend_env()).
    setenv("GGML_VK_DISABLE_COOPMAT2", "1", 1);
    setenv("MAPGGML_F16_GEMM_ACC32", "1", 1);

    ggml_backend_t bev = ggml_backend_vk_init(0);
    ggml_backend_t bec = ggml_backend_cuda_init(0);
    if (!bev) { printf("FATAL: no Vulkan backend\n"); return 1; }

    printf("qkv/proj family  k=1024 m=1024 n=1370, F16 weight x F32 act, "
           "FP32 accumulate\n");
    printf("n_rep=%d  iters=%d  min-of-N per cell\n", n_rep, iters);
    printf("working set: n_rep x 2.1 MB weight + n_rep x 5.6 MB act = %.1f MB"
           "  (4090 L2 = 72 MB)\n",
           n_rep * (1024.0 * 1024 * 2 + 1024.0 * 1370 * 4) / 1e6);
    printf("production: 147 F16 linears = 604 MB of weights, 8.4x L2, each "
           "read once per inference\n\n");

    printf("in-situ reference (22.17, quiet GPU, device timestamps):\n");
    printf("  CUDA 32 us/node   Vulkan 49 us/node   -> Vulkan/CUDA 1.53x\n\n");

    struct Cell { const char* name; int topo; bool flush; };
    const Cell cells[6] = {
        {"independent  + L2 warm  (the shipped protocol)", 0, false},
        {"independent  + L2 flush                        ", 0, true},
        {"chained      + L2 warm                         ", 1, false},
        {"chained      + L2 flush                         ", 1, true},
        {"grouped x4   + L2 warm  (production topology)  ", 2, false},
        {"grouped x4   + L2 flush  (production topology)  ", 2, true},
    };

    printf("%-52s %12s %12s %10s\n", "cell", "CUDA us", "Vulkan us", "V/C");
    double ref[6] = {0, 0, 0, 0, 0, 0};
    for (int c = 0; c < 6; ++c) {
        double tc = 0, tv = 0, p50;
        if (bec) {
            Built b = build_family(bec, n_rep, cells[c].topo, true);
            Flush f = cells[c].flush ? build_flush(bec) : Flush{};
            tc = run(bec, b, cells[c].flush ? &f : nullptr, n_rep, warmup,
                     iters, &p50) * 1e3;
            destroy(b);
            if (cells[c].flush) destroy_flush(f);
        }
        {
            Built b = build_family(bev, n_rep, cells[c].topo, true);
            Flush f = cells[c].flush ? build_flush(bev) : Flush{};
            tv = run(bev, b, cells[c].flush ? &f : nullptr, n_rep, warmup,
                     iters, &p50) * 1e3;
            destroy(b);
            if (cells[c].flush) destroy_flush(f);
        }
        ref[c] = tc > 0 ? tv / tc : 0.0;
        printf("%-52s %12.2f %12.2f %10.3f\n", cells[c].name, tc, tv, ref[c]);
    }

    printf("\nreading:\n");
    printf("  independent vs chained isolates the DEPENDENCY TOPOLOGY;\n");
    printf("  warm vs flush isolates the CACHE STATE;\n");
    printf("  the cell that reproduces the in-situ 32/49 us and 1.53x is the\n"
           "  protocol the microbench should use; any other cell is a different\n"
           "  measurement, not a wrong one.\n");

    if (bec) ggml_backend_free(bec);
    ggml_backend_free(bev);
    return 0;
}
