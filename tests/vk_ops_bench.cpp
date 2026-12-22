// moge3/moge2 Vulkan op microbench for the three UNPROVEN levers of the
// 2026-12-10 profile (tests-only, no ggml patch).
//
// WHY: after ggml patch 0008 (im2col adjacent-ow) the moge3 Vulkan profile is
//   IM2COL 74 x 164.3 us = 12161 us (20.2%)
//   CONCAT 186 x  29.99 us = 5578 us ( 9.3%)
//   CONT   386 x   8.58 us = 3313 us ( 5.5%)
//   total 60194.6 us
// A profile share is a HYPOTHESIS, not a lever (AGENTS.md pitfall #50: "at the
// bandwidth bound" is a claim about bytes per second). This bench measures, on
// the REAL shapes recovered from `--dot /tmp/moge3.dot`, whether each op has
// headroom at all:
//
//   A  device ceiling (elementwise add, 2R+1W, readback guard)
//   B  CONCAT: the builder's pad_replicate_moge chain (4 conts + 4 concats +
//      the outer ggml_cont) vs ONE ggml_pad_ext kernel of identical dst shape.
//      The border VALUE differs (zero vs replicate) but the TRAFFIC is
//      identical, so the ratio is a hard bound on what a Vulkan pad-replicate
//      shader could win. Also isolates the outer ggml_cont (B2), which is
//      redundant: ggml_concat's dst is already contiguous and ggml_cont_impl
//      has no contiguous early-return.
//   C  CONT: the conv_2d_f32 tail `cont(permute(r,0,1,3,2))` vs
//      `reshape_4d(r, OW,OH,Cout,1)` at S == 1 (the MoGe batch-S=1 fast path;
//      the runtime supports S>=1 and uses the generic cont for S>1). At S == 1
//      the permuted view's flat layout is
//      IDENTICAL to the cont's output, so the reshape is a zero-copy
//      replacement. Bit-exactness is proved by readback memcmp, not by
//      argument.
//   D  IM2COL: the four real ConvStack shapes at F32 dst (what Vulkan runs
//      today — all 2679 moge3 graph nodes are f32) vs F16 dst (what CUDA's
//      conv_2d_p16_moge runs). Also re-measures the post-0008 write rate
//      against the ceiling so the "1.2x left" claim is a number.
//   E  FULL conv (D alone is not a lever — the F16 dst also changes the
//      GEMM's src0 dtype).
//
// ROUND 2 (2026-12-10b) — the post-0009 profile's remaining big rows, none of
// which had ever been microbenched. Every shape below is read back from
// `vggt-cli --dot /tmp/moge3_post0009.dot` AND from the perf-logger rows of
// `benchmarks/results/moge3/vk_profile_moge3_post0009_2026-12-10.txt`:
//   F  MUL_MAT encoder linears, F32 weight (what Vulkan runs today) vs F16
//      weight. This is the ROOT-CAUSE lever of the round: `f16_native_prefixes()`
//      is gated on `be.name.rfind("CUDA",0)==0`, so Vulkan widens all 147
//      GGUF-F16 linears to F32 while CUDA keeps them F16 (h16816gemm). The
//      profile rows are 96 + 24 + 24 + 4 + 1 = 149 f32 mul_mats = 16835.9 us
//      (31.8% of the 52902.8 us total). src1 stays F32 in every arm because
//      the activation is produced by an upstream F32 op — an F16 src1 is
//      measured only as an upper bound, it is not implementable.
//   G  ADD: 221 of the 368 ADD nodes are {1024,1370} (2R+1W = 16.8 MB). This
//      section measures whether they are already at the device ceiling. If
//      they are, the honest verdict is FALSIFIED and no bias-fusion lever is
//      attempted.
//   H  FLASH_ATTN_EXT {64,16,1370} x24 = 5375.0 us (10.2%). F32 K/V (Vulkan
//      today, the whole graph is f32) vs F16 K/V (what CUDA's flash path
//      converts to internally).
//   I  IM2COL: the 28 nodes the round-1 section D did NOT cover (the 1x1
//      convs and the two patch-embed shapes), F32 vs F16 dst.
//
// BACKEND OPTIONS (pitfall #58): this bench calls ggml_backend_vk_init()
// directly, which does NOT inherit `BackendOptions::vk_coopmat2 = false`.
// main() therefore setenv()s GGML_VK_DISABLE_COOPMAT2 itself so the bench
// runs the same KHR_coopmat path production runs. Set
// MAPGGML_BENCH_NV_COOPMAT2=1 to opt back into the non-production path; the
// device line ggml prints to stderr ("matrix cores: ...") is the tell and is
// echoed into stdout by main().
//
// LAYOUT (iron rule #4): every shape below is written as ggml ne[] with ne[0]
// FASTEST, i.e. {W, H, C, S}. The moge ConvStack activations are {W,H,C,1};
// ggml_im2col's dst is {IC*KH*KW, OW, OH, batch} (CHW fastest).
//
// SHAPES (from the dot graph, 2026-12-10, moge3 f16 518x518 S=1):
//   pad chain   x4  {592,592,64}   x14 {296,296,64}
//               x14 {148,148,128}  x14 {74,74,256}
//   conv tail   x8  {592,592,32}   x18 {296,296,64}   x18 {148,148,128}
//               x18 {74,74,256}    x13 {37,37,1024}
//   im2col      x4  {576,592,592}  x14 {576,296,296}
//               x14 {1152,148,148} x14 {2304,74,74}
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
#include <functional>
#include <string>
#include <vector>

struct Built {
    ggml_context*             ctx   = nullptr;
    ggml_cgraph*              gf    = nullptr;
    ggml_tensor*              y     = nullptr;
    ggml_gallocr_t            alloc = nullptr;
    std::vector<ggml_tensor*> leaves;
    std::vector<ggml_backend_buffer_t> bufs;
};

// round_f16: upload fp16-rounded VALUES into an F32 tensor.
//
// WHY: the F16-weight lever is only meaningful when both arms see the SAME
// numbers. The production weights are GGUF-F16, and stage_weights() widens
// them to F32 LOSSLESSLY on Vulkan, so the F32 arm and a hypothetical F16 arm
// have bit-identical operands. A bench that uploads raw det() into the F32
// arm and fp16(det()) into the F16 arm manufactures a 2^-11 per-element
// rounding difference that production never has, and the resulting max-rel
// number says nothing about the lever. Only the GEMM's INTERNAL precision
// (FP32 accumulate vs FP16) is a real difference and that is what this
// switch isolates.
static void fill_det(ggml_tensor* t, bool round_f16 = false) {
    const size_t n = ggml_nelements(t);
    std::vector<float> h(n);
    for (size_t i = 0; i < n; i++) {
        h[i] = (float)((i * 2654435761u) % 1000) / 500.0f - 1.0f;
    }
    std::vector<ggml_fp16_t> h16;
    if (t->type == GGML_TYPE_F16 || round_f16) {
        h16.resize(n);
        ggml_fp32_to_fp16_row(h.data(), h16.data(), n);
    }
    if (round_f16) ggml_fp16_to_fp32_row(h16.data(), h.data(), (int)n);
    // type-aware upload: an F16 leaf's nbytes is 2n, so handing it the F32
    // vector would overrun the device buffer.
    if (t->type == GGML_TYPE_F16) {
        ggml_backend_tensor_set(t, h16.data(), 0, ggml_nbytes(t));
    } else {
        ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
    }
}

// leaf inputs get DEDICATED external buffers: gallocr reuses INPUT-flagged leaf
// buffers after their last in-graph consumer (AGENTS.md pitfall #16) and this
// bench computes the SAME graph N times. The intermediates and the output come
// from gallocr, which SKIPS any tensor that already has data or a buffer
// (ggml_gallocr_is_allocated) — so the leaves must be allocated FIRST, and the
// gallocr must stay alive for the readback.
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

// N INDEPENDENT copies of the same op inside ONE graph.
//
// WHY (floor): `ggml_backend_graph_compute` on this box has a ~0.032 ms fixed
// floor (submit + fence + host round trip). The first run of sections G/I
// reported every shape at exactly 0.032 / 0.060 / 0.088 / 0.117 / 0.173 ms —
// a 0.0285 ms quantum, i.e. the OP was never measured at all, only the floor.
// Putting N copies in one graph amortises the floor by N.
//
// WHY (independent leaves): the second run shared ONE pair of leaves across all
// N copies, and section G then reported 2259 GB/s for {1024,1370} — 2.38x the
// measured 948 GB/s DRAM ceiling, which is only reachable from the 4090's
// 72 MB L2 (32 copies x 11.2 MB of shared input fits). Production does NOT
// share operands: the 96 encoder mul_mats each read a different layer's
// weight and a different layer's activation, and the 221 ADDs read different
// tensors. So each copy gets its OWN leaves here, which is what makes the
// traffic real. A shared-leaf arm is still printed for the compute-bound
// shapes (section F) so the two are distinguishable.
//
// Returns the PER-OP time in ms (total / n_rep).
//
// round_f16_idx: index WITHIN one rep's leaf list whose F32 buffer must be
// filled with fp16-rounded values (-1 = none). Section F uses 0 (the weight),
// because the GGUF weights are F16 and the Vulkan staging widens them
// losslessly — rounding the weight arm's F32 buffer makes the two arms
// numerically identical, which is the only way the max-rel column isolates
// the GEMM's internal precision instead of measuring the bench's own upload.
static Built build_multi(ggml_backend_t be, size_t n_tensors, int n_rep,
                         const std::function<std::vector<ggml_tensor*>(ggml_context*, int)>& mk_leaves,
                         const std::function<ggml_tensor*(ggml_context*, int, const std::vector<ggml_tensor*>&)>& mk_op,
                         int round_f16_idx = -1) {
    Built b;
    ggml_init_params ip = {
        ggml_tensor_overhead() * (n_tensors * (size_t)(n_rep + 1)) + ggml_graph_overhead(),
        nullptr, true};
    b.ctx = ggml_init(ip);
    std::vector<std::vector<ggml_tensor*>> reps;
    for (int i = 0; i < n_rep; i++) {
        reps.push_back(mk_leaves(b.ctx, i));
        for (ggml_tensor* t : reps.back()) b.leaves.push_back(t);
    }
    b.gf = ggml_new_graph(b.ctx);
    for (int i = 0; i < n_rep; i++) {
        ggml_tensor* y = mk_op(b.ctx, i, reps[i]);
        ggml_set_output(y);
        ggml_build_forward_expand(b.gf, y);
        if (i == 0) b.y = y;
    }
    for (size_t li = 0; li < b.leaves.size(); li++) {
        ggml_tensor* t = b.leaves[li];
        ggml_set_input(t);
        ggml_backend_buffer_t buf = ggml_backend_alloc_buffer(be, ggml_nbytes(t));
        ggml_backend_tensor_alloc(buf, t, ggml_backend_buffer_get_base(buf));
        b.bufs.push_back(buf);
        const bool rf = round_f16_idx >= 0 &&
                        (int)(li % reps[0].size()) == round_f16_idx;
        fill_det(t, rf);
    }
    b.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    ggml_gallocr_alloc_graph(b.alloc, b.gf);
    return b;
}

static double run(ggml_backend_t be, Built& b, int warmup, int iters, double* p50) {
    for (int i = 0; i < warmup; i++) ggml_backend_graph_compute(be, b.gf);
    std::vector<double> ms;
    for (int i = 0; i < iters; i++) {
        auto t0 = std::chrono::steady_clock::now();
        ggml_backend_graph_compute(be, b.gf);
        auto t1 = std::chrono::steady_clock::now();
        ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    if (p50) *p50 = ms[ms.size() / 2];
    return ms.front();
}

// per-op time for a build_multi graph: total / n_rep, so the ~0.032 ms
// per-graph floor is amortised instead of dominating a sub-0.1 ms op.
static double run_per_op(ggml_backend_t be, Built& b, int n_rep,
                         int warmup, int iters, double* p50) {
    const double t = run(be, b, warmup, iters, p50);
    if (p50) *p50 /= n_rep;
    return t / n_rep;
}

static std::vector<float> readback(ggml_tensor* t) {
    std::vector<float> out(ggml_nelements(t));
    ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
    return out;
}

// Type-aware readback: an F16 tensor's nbytes is 2*ne, so reading it straight
// into a float vector over-reads the device buffer and trips the backend
// nbytes assert (AGENTS.md pitfall #31b).
static std::vector<float> readback_any(ggml_tensor* t) {
    const size_t n = ggml_nelements(t);
    if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> h(n);
        ggml_backend_tensor_get(t, h.data(), 0, ggml_nbytes(t));
        std::vector<float> out(n);
        ggml_fp16_to_fp32_row(h.data(), out.data(), (int)n);
        return out;
    }
    return readback(t);
}

// max |a-b| / max(|a|, eps) over the whole buffer — the scalar that decides
// whether an F16 arm is a real lever or a silent precision regression.
static double max_rel_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return -1.0;
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); i++) {
        const double d = std::fabs((double)a[i] - (double)b[i]);
        const double s = std::fabs((double)a[i]);
        if (s > 1e-6) {
            const double r = d / s;
            if (r > worst) worst = r;
        } else if (d > 1e-6) {
            return 1e9;  // reference is ~0 but the arm is not
        }
    }
    return worst;
}


// Per-GRAPH fixed cost (submit + fence + host round trip) for one backend.
//
// WHY: every per-op number in sections K/L/M is total_graph_time / n_rep, so a
// floor of 0.032 ms (Vulkan) or ~0.1 ms (CUDA, measured here) leaks into each
// per-op figure. At n_rep = 4 that is 8 us (vk) / 25 us (cu) per op, which is
// the same order as the GEMMs being compared. This measures the floor with a
// graph that contains exactly ONE trivial node, so it can be subtracted.
static double measure_floor(ggml_backend_t be, int warmup, int iters) {
    Built b = build(be, 4, [&](ggml_context* ctx, std::vector<ggml_tensor*>& lv) {
        ggml_tensor* a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 8, 8, 1, 1);
        lv.push_back(a);
        return ggml_add(ctx, a, a);
    });
    double p50;
    const double t = run(be, b, warmup, iters, &p50);
    destroy(b);
    return t;
}

// ---------------- L2 flush (section P proved the n_rep bench needs it) ----
//
// WHY: section P swept n_rep on ADD {1024,1370}+{1024,1370} and found the
// per-op time is flat at ~0.006-0.009 ms while the working set (16.8 MB x
// n_rep) stays inside the RTX 4090's 72 MB L2, then jumps to ~0.020 ms once it
// passes it. At n_rep=4 the "bandwidth" is 1951 GB/s (vk) / 2938 GB/s (cu),
// i.e. 1.9x/2.9x the 1.008 TB/s DRAM peak, and the Vulkan/CUDA ratio is 0.66x;
// at n_rep>=8 it is 807/883 GB/s and the ratio is 1.09x. Every n_rep-based
// per-op number in K/L/N taken below the L2 line is therefore fictional and
// the ratio does not transfer to the real graph, whose activations are
// hundreds of MB.
//
// This graph moves 768 MB (one 256 MB add: 2R+1W) and is computed UNTIMED
// before every timed iteration, so the timed op starts with a cold L2 without
// inflating n_rep (which would drag in section M's O(N^2) per-graph cost).
// MAPGGML_BENCH_NO_L2_FLUSH=1 restores the un-flushed behaviour, which is the
// control arm for every number below.
static Built build_flush(ggml_backend_t be) {
    return build(be, 4, [&](ggml_context* ctx, std::vector<ggml_tensor*>& lv) {
        ggml_tensor* a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t)64 << 20, 1);
        lv.push_back(a);
        return ggml_add(ctx, a, a);
    });
}

static double run_flushed(ggml_backend_t be, Built& b, Built& fl, int n_rep,
                          int warmup, int iters, double* p50) {
    const bool no_flush = getenv("MAPGGML_BENCH_NO_L2_FLUSH") != nullptr;
    for (int i = 0; i < warmup; i++) ggml_backend_graph_compute(be, b.gf);
    std::vector<double> ms;
    for (int i = 0; i < iters; i++) {
        if (!no_flush) ggml_backend_graph_compute(be, fl.gf);
        auto t0 = std::chrono::steady_clock::now();
        ggml_backend_graph_compute(be, b.gf);
        auto t1 = std::chrono::steady_clock::now();
        ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    if (p50) *p50 = ms[ms.size() / 2] / n_rep;
    return ms.front() / n_rep;
}

int main(int argc, char** argv) {
    const char* only = argc > 1 ? argv[1] : "ABCDEFGHIJKLMNPQ";
    const int warmup = 5, iters = 20;

    // The CUDA arm of section K must run the PRODUCTION compute type, and
    // ggml-cuda's get_compute_type() latches the env on its FIRST call, so set
    // it here (before any graph compute) rather than inside the section.
    setenv("MAPGGML_F16_GEMM_ACC32", "1", 1);

    // PRODUCTION BACKEND OPTIONS (AGENTS.md pitfall #58). src/backend.cpp
    // apply_vulkan_default_knobs() does `setenv("GGML_VK_DISABLE_COOPMAT2",
    // "1", 0)` because BackendOptions::vk_coopmat2 defaults to false; this
    // bench inits the backend itself, so it has to transport the same knob or
    // every GEMM number below is measured on a shader path production never
    // runs. Overwrite=1 is deliberate: an inherited stale variable must not
    // silently re-pin the wrong arm here.
    if (getenv("MAPGGML_BENCH_NV_COOPMAT2") != nullptr) {
        unsetenv("GGML_VK_DISABLE_COOPMAT2");
        printf("BACKEND OPTIONS: NV_coopmat2 (NON-PRODUCTION, opt-in via "
               "MAPGGML_BENCH_NV_COOPMAT2)\n");
    } else {
        setenv("GGML_VK_DISABLE_COOPMAT2", "1", 1);
        printf("BACKEND OPTIONS: production (BackendOptions::vk_coopmat2=false"
               " -> GGML_VK_DISABLE_COOPMAT2=1 -> KHR_coopmat)\n");
    }
    printf("device line (stderr, from ggml_vulkan init): matrix cores should"
           " read KHR_coopmat\n");
    fflush(stdout);

    ggml_backend_t be = ggml_backend_vk_init(0);
    if (!be) { fprintf(stderr, "vulkan backend init failed\n"); return 1; }
    printf("backend: %s\n", ggml_backend_name(be));

    double ceiling_gbs = 0.0;

    // ---------------- A: device ceiling ----------------
    if (strchr(only, 'A')) {
        const size_t n = (size_t)592 * 592 * 576;
        Built b = build(be, 8, [&](ggml_context* ctx, std::vector<ggml_tensor*>& lv) {
            ggml_tensor* a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
            ggml_tensor* c = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
            lv.push_back(a); lv.push_back(c);
            return ggml_add(ctx, a, c);
        });
        double p50;
        const double mn = run(be, b, warmup, iters, &p50);
        // readback guard: recompute the expected a[i]+a[i] on the host with the
        // SAME fill formula. A graph that did not run leaves the output
        // untouched, which is how the first im2col bench's bogus 51676 GB/s
        // row was caught (AGENTS.md pitfall #53f).
        auto det = [](size_t i) {
            return (float)((i * 2654435761u) % 1000) / 500.0f - 1.0f;
        };
        std::vector<float> got(4, -12345.0f);
        ggml_backend_tensor_get(b.y, got.data(), (n - 4) * sizeof(float), 4 * sizeof(float));
        const bool ran = got[0] == 2.0f * det(n - 4) && got[3] == 2.0f * det(n - 1);
        ceiling_gbs = 3.0 * (double)n * sizeof(float) / (mn / 1e3) / 1e9;
        printf("\n[A] DEVICE CEILING  elementwise add 2x%.0f MB in + %.0f MB out"
               "  min %8.3f ms  => %7.1f GB/s  [%s]\n",
               (double)n * 4 / 1e6, (double)n * 4 / 1e6, mn, ceiling_gbs,
               ran ? "readback 2*det(i) OK" : "!!! GRAPH DID NOT RUN");
        destroy(b);
    }

    // ---------------- B: CONCAT / pad chain ----------------
    if (strchr(only, 'B')) {
        printf("\n[B] CONCAT: builder pad_replicate_moge chain vs ONE ggml_pad_ext\n");
        printf("    %-14s %10s %10s %10s %10s %8s\n", "shape", "chain", "chain-nocont",
               "pad_ext", "chain/pad", "bytes");
        struct PadShape { int W; int H; int C; int count; };
        const PadShape ps[] = {
            {592, 592,  64,  4}, {296, 296,  64, 14},
            {148, 148, 128, 14}, { 74,  74, 256, 14},
        };
        double tot_chain = 0, tot_nocont = 0, tot_pad = 0;
        for (const auto& s : ps) {
            const int64_t W = s.W, H = s.H, C = s.C;
            auto chain = [&](bool outer_cont) {
                return build(be, 32, [&](ggml_context* ctx, std::vector<ggml_tensor*>& lv) {
                    ggml_tensor* x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, W, H, C, 1);
                    lv.push_back(x);
                    ggml_tensor* left = ggml_cont(ctx, ggml_view_4d(
                        ctx, x, 1, H, C, 1, x->nb[1], x->nb[2], x->nb[3], 0));
                    ggml_tensor* right = ggml_cont(ctx, ggml_view_4d(
                        ctx, x, 1, H, C, 1, x->nb[1], x->nb[2], x->nb[3],
                        (W - 1) * x->nb[0]));
                    ggml_tensor* mid = ggml_concat(ctx, ggml_concat(ctx, left, x, 0), right, 0);
                    ggml_tensor* top = ggml_cont(ctx, ggml_view_4d(
                        ctx, mid, W + 2, 1, C, 1, mid->nb[1], mid->nb[2], mid->nb[3], 0));
                    ggml_tensor* bot = ggml_cont(ctx, ggml_view_4d(
                        ctx, mid, W + 2, 1, C, 1, mid->nb[1], mid->nb[2], mid->nb[3],
                        (size_t)(H - 1) * mid->nb[1]));
                    ggml_tensor* y = ggml_concat(ctx, ggml_concat(ctx, top, mid, 1), bot, 1);
                    return outer_cont ? ggml_cont(ctx, y) : y;
                });
            };
            Built b1 = chain(true);
            Built b2 = chain(false);
            Built b3 = build(be, 8, [&](ggml_context* ctx, std::vector<ggml_tensor*>& lv) {
                ggml_tensor* x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, W, H, C, 1);
                lv.push_back(x);
                return ggml_pad_ext(ctx, x, 1, 1, 1, 1, 0, 0, 0, 0);
            });
            double p50;
            const double t1 = run(be, b1, warmup, iters, &p50);
            const double t2 = run(be, b2, warmup, iters, &p50);
            const double t3 = run(be, b3, warmup, iters, &p50);
            const double dst_mb = (double)(W + 2) * (H + 2) * C * 4 / 1e6;
            const double src_mb = (double)W * H * C * 4 / 1e6;
            printf("    %-14s %9.3fms %9.3fms %9.3fms %9.2fx %7.0fMB\n",
                   (std::to_string(s.W) + "x" + std::to_string(s.H) + "x" +
                    std::to_string(s.C)).c_str(), t1, t2, t3, t1 / t3, dst_mb);
            printf("      %-12s (pad_ext: %.0f MB read + %.0f MB write = %.0f MB"
                   " @ %.0f GB/s)\n", "", src_mb, dst_mb, src_mb + dst_mb,
                   (src_mb + dst_mb) / (t3 / 1e3) / 1e3);
            tot_chain += t1 * s.count;
            tot_nocont += t2 * s.count;
            tot_pad += t3 * s.count;
            destroy(b1); destroy(b2); destroy(b3);
        }
        printf("    weighted by the real node counts (4/14/14/14):\n");
        printf("      chain          %8.3f ms\n", tot_chain);
        printf("      chain-nocont   %8.3f ms   (outer ggml_cont costs %.3f ms)\n",
               tot_nocont, tot_chain - tot_nocont);
        printf("      pad_ext        %8.3f ms\n", tot_pad);
        printf("      WIN AVAILABLE  %8.3f ms  (%.2fx on the pad chain)\n",
               tot_chain - tot_pad, tot_chain / tot_pad);
    }

    // ---------------- C: CONT / conv tail ----------------
    if (strchr(only, 'C')) {
        printf("\n[C] CONT: conv_2d_f32 tail cont(permute(r,0,1,3,2)) vs reshape_4d\n");
        printf("    %-14s %10s %10s %10s %10s\n", "shape", "cont(perm)", "reshape",
               "ratio", "bit-exact");
        struct TailShape { int OW; int OH; int Cout; int count; };
        const TailShape ts[] = {
            {592, 592,  32,  8}, {296, 296,  64, 18}, {148, 148, 128, 18},
            { 74,  74, 256, 18}, { 37,  37, 1024, 13},
        };
        double tot_cont = 0, tot_resh = 0;
        for (const auto& s : ts) {
            const int64_t OW = s.OW, OH = s.OH, Cout = s.Cout;
            Built b1 = build(be, 8, [&](ggml_context* ctx, std::vector<ggml_tensor*>& lv) {
                ggml_tensor* r = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, OW, OH, 1, Cout);
                lv.push_back(r);
                return ggml_cont(ctx, ggml_permute(ctx, r, 0, 1, 3, 2));
            });
            Built b2 = build(be, 8, [&](ggml_context* ctx, std::vector<ggml_tensor*>& lv) {
                ggml_tensor* r = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, OW, OH, 1, Cout);
                lv.push_back(r);
                return ggml_reshape_4d(ctx, r, OW, OH, Cout, 1);
            });
            double p50;
            const double t1 = run(be, b1, warmup, iters, &p50);
            const double t2 = run(be, b2, warmup, iters, &p50);
            const std::vector<float> v1 = readback(b1.y);
            const std::vector<float> v2 = readback(b2.y);
            const bool same = v1.size() == v2.size() &&
                              memcmp(v1.data(), v2.data(), v1.size() * sizeof(float)) == 0;
            printf("    %-14s %9.3fms %9.3fms %9.2fx %10s\n",
                   (std::to_string(s.OW) + "x" + std::to_string(s.OH) + "x" +
                    std::to_string(s.Cout)).c_str(), t1, t2, t1 / t2,
                   same ? "IDENTICAL" : "!!! DIFFER");
            tot_cont += t1 * s.count;
            tot_resh += t2 * s.count;
            destroy(b1); destroy(b2);
        }
        printf("    weighted by the real node counts (8/18/18/18/13):\n");
        printf("      cont(permute)  %8.3f ms\n", tot_cont);
        printf("      reshape_4d     %8.3f ms\n", tot_resh);
        printf("      WIN AVAILABLE  %8.3f ms\n", tot_cont - tot_resh);
    }

    // ---------------- D: IM2COL dst dtype ----------------
    if (strchr(only, 'D')) {
        printf("\n[D] IM2COL: F32 dst (Vulkan today) vs F16 dst (CUDA's conv_2d_p16_moge)\n");
        printf("    %-16s %10s %10s %10s %10s %10s\n", "shape", "f32 min", "f32 GB/s",
               "f16 min", "f16 GB/s", "f32/f16");
        struct ImShape { int OW; int IC; int count; const char* tag; };
        const ImShape is[] = {
            {592,  64,  4, "lvl0 592"},
            {296,  64, 14, "lvl1 296"},
            {148, 128, 14, "lvl2 148"},
            { 74, 256, 14, "lvl3  74"},
        };
        double tot32 = 0, tot16 = 0;
        for (const auto& s : is) {
            const int OW = s.OW, OH = s.OW, IC = s.IC;
            const int IW = OW + 2, IH = OH + 2;  // the chain already padded by 1
            auto mk = [&](ggml_type dt) {
                return build(be, 16, [&](ggml_context* ctx, std::vector<ggml_tensor*>& lv) {
                    ggml_tensor* a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 3, 3, IC, 1);
                    ggml_tensor* b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, IW, IH, IC, 1);
                    lv.push_back(a); lv.push_back(b);
                    return ggml_im2col(ctx, a, b, 1, 1, 0, 0, 1, 1, true, dt);
                });
            };
            Built b32 = mk(GGML_TYPE_F32);
            Built b16 = mk(GGML_TYPE_F16);
            double p50;
            const double t32 = run(be, b32, warmup, iters, &p50);
            const double t16 = run(be, b16, warmup, iters, &p50);
            const size_t n_dst = (size_t)OW * OH * IC * 9;
            const double w32 = (double)n_dst * 4 / (t32 / 1e3) / 1e9;
            const double w16 = (double)n_dst * 2 / (t16 / 1e3) / 1e9;
            printf("    %-16s %9.3fms %9.1f %9.3fms %9.1f %9.2fx\n",
                   s.tag, t32, w32, t16, w16, t32 / t16);
            tot32 += t32 * s.count;
            tot16 += t16 * s.count;
            destroy(b32); destroy(b16);
        }
        printf("    weighted by the real node counts (4/14/14/14):\n");
        printf("      F32 dst        %8.3f ms\n", tot32);
        printf("      F16 dst        %8.3f ms\n", tot16);
        printf("      WIN AVAILABLE  %8.3f ms  (%.2fx)\n", tot32 - tot16, tot32 / tot16);
        printf("    NOTE the profile's IM2COL total is 12161 us over 74 nodes; this\n"
               "    bench covers 46 of them (the 3x3 ConvStack ones).\n");
    }

    // ---------------- E: FULL conv, F32 vs F16 im2col dst ----------------
    // Section D measures im2col ALONE, which is not a lever: the F16 dst also
    // changes the GEMM's src0 dtype, so the conv could get slower overall. This
    // section builds the whole conv_2d_f32 chain (im2col -> reshape_2d ->
    // mul_mat -> reshape_4d -> permute -> cont) with the tail IDENTICAL in
    // both arms, so the only difference is the im2col dst dtype. OC comes from
    // the profile's MUL_MAT rows (m=OW*OH, n=OC, k=IC*9).
    if (strchr(only, 'E')) {
        printf("\n[E] FULL CONV (im2col+mul_mat+tail): F32 vs F16 im2col dst\n");
        printf("    %-16s %10s %10s %10s %10s %10s\n", "shape", "f32/f32", "f16im/f32w",
               "f16im/f16w", "vs f32", "vs f32");
        struct CvShape { int OW; int IC; int OC; int count; const char* tag; };
        const CvShape cs[] = {
            {592,  64,  32,  4, "lvl0 592"},
            {296,  64,  64, 14, "lvl1 296"},
            {148, 128, 128, 14, "lvl2 148"},
            { 74, 256, 256, 14, "lvl3  74"},
        };
        double tot32 = 0, tot16 = 0, tot16w = 0;
        for (const auto& s : cs) {
            const int64_t OW = s.OW, OH = s.OW, IC = s.IC, OC = s.OC;
            const int64_t IW = OW + 2, IH = OH + 2;
            auto mk = [&](ggml_type dt, ggml_type wt) {
                return build(be, 24, [&](ggml_context* ctx, std::vector<ggml_tensor*>& lv) {
                    ggml_tensor* a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 3, 3, IC, 1);
                    ggml_tensor* b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, IW, IH, IC, 1);
                    ggml_tensor* w = ggml_new_tensor_2d(ctx, wt, IC * 9, OC);
                    lv.push_back(a); lv.push_back(b); lv.push_back(w);
                    ggml_tensor* im = ggml_im2col(ctx, a, b, 1, 1, 0, 0, 1, 1, true, dt);
                    ggml_tensor* r = ggml_mul_mat(
                        ctx, ggml_reshape_2d(ctx, im, im->ne[0], im->ne[3] * im->ne[2] * im->ne[1]), w);
                    r = ggml_reshape_4d(ctx, r, im->ne[1], im->ne[2], im->ne[3], OC);
                    return ggml_cont(ctx, ggml_permute(ctx, r, 0, 1, 3, 2));
                });
            };
            Built b32   = mk(GGML_TYPE_F32, GGML_TYPE_F32);
            Built b16   = mk(GGML_TYPE_F16, GGML_TYPE_F32);
            Built b16w  = mk(GGML_TYPE_F16, GGML_TYPE_F16);
            double p50;
            const double t32  = run(be, b32,  warmup, iters, &p50);
            const double t16  = run(be, b16,  warmup, iters, &p50);
            const double t16w = run(be, b16w, warmup, iters, &p50);
            // CORRECTNESS GUARD: a faster arm that computes the wrong thing is
            // not a lever. Both F16 arms must agree with the F32 arm.
            const std::vector<float> v32  = readback(b32.y);
            const std::vector<float> v16  = readback(b16.y);
            const std::vector<float> v16w = readback(b16w.y);
            const bool same16  = v32.size() == v16.size()  &&
                                 memcmp(v32.data(), v16.data(),  v32.size() * sizeof(float)) == 0;
            const bool same16w = v32.size() == v16w.size() &&
                                 memcmp(v32.data(), v16w.data(), v32.size() * sizeof(float)) == 0;
            printf("    %-16s %9.3fms %9.3fms %9.3fms %9.2fx %9.2fx  bit-exact %s/%s\n",
                   s.tag, t32, t16, t16w, t32 / t16, t32 / t16w,
                   same16 ? "YES" : "NO", same16w ? "YES" : "NO");
            tot32 += t32 * s.count;
            tot16 += t16 * s.count;
            tot16w += t16w * s.count;
            destroy(b32); destroy(b16); destroy(b16w);
        }
        printf("    weighted by the real node counts (4/14/14/14):\n");
        printf("      F32 im2col + F32 w  %8.3f ms\n", tot32);
        printf("      F16 im2col + F32 w  %8.3f ms   win %7.3f ms (%.2fx)\n",
               tot16, tot32 - tot16, tot32 / tot16);
        printf("      F16 im2col + F16 w  %8.3f ms   win %7.3f ms (%.2fx)  <- CUDA parity\n",
               tot16w, tot32 - tot16w, tot32 / tot16w);
    }

    // ---------------- F: encoder linears, F32 w vs F16 w ----------------
    // ROOT-CAUSE LEVER of round 2. f16_native_prefixes() is gated on
    // `be.name.rfind("CUDA",0)==0` in stage_weights(), so on Vulkan all 147
    // GGUF-F16 linears are widened to F32 and the GEMM runs
    // mul_mat_f32_f32, while CUDA keeps them F16 (h16816gemm + patch 0005's
    // FP32 accumulate). The profile rows are 96+24+24+4+1 = 149 f32
    // mul_mats = 16835.9 us, 31.8% of the 52902.8 us total.
    //
    // ggml_mul_mat(a, b): a = {k, m}, b = {k, n}, dst = {m, n}. The
    // perf-logger prints m = dst->ne[0], n = dst->ne[1], k = src1->ne[0], and
    // the "f32"/"f16" tag is src0's TYPE — so "MUL_MAT f32 m=1024 n=1370
    // k=1024" is a {1024,1024} F32 weight times a {1024,1370} F32 activation.
    //
    // src1 stays F32 in the shipped arm: the activation comes from an
    // upstream F32 op, so an F16 src1 is NOT implementable without
    // converting the whole stream. It is measured as an upper bound only.
    if (strchr(only, 'F')) {
        printf("\n[F] MUL_MAT encoder linears: F32 weight (Vulkan today) vs F16 weight\n");
        printf("    src1 (activation) is F32 in the shipped arm; the F16/F16 column"
               " is an UPPER BOUND, not implementable.\n");
        printf("    every time below is PER-OP: n_rep INDEPENDENT copies in one"
               " graph, so the ~0.032 ms\n    per-graph floor is amortised instead"
               " of dominating the measurement.\n");
        printf("    %-20s %4s %3s %9s %9s %9s %8s %8s %8s %9s\n",
               "src0{k,m}x src1{k,n}", "cnt", "rep", "f32w ms", "f16w ms", "f16/f16",
               "f32 TF", "f16 TF", "ratio", "max rel");
        struct LShape { int k; int m; int n; int count; int rep; const char* tag; };
        const LShape ls[] = {
            {1024, 1024, 1370, 96, 16, "qkv/proj 1024x1024"},
            {4096, 1024, 1370, 24,  8, "fc1 4096->1024"},
            {1024, 4096, 1370, 24,  8, "fc2 1024->4096"},
            {1024, 1369, 1024,  4, 16, "neck 1024x1369"},
            { 588, 1369, 1024,  1,  8, "patch 588x1369"},
        };
        double tot32 = 0, tot16 = 0, tot16b = 0;
        for (const auto& s : ls) {
            const int64_t k = s.k, m = s.m, n = s.n;
            auto mk = [&](ggml_type wt, ggml_type at) {
                return build_multi(be, 8, s.rep,
                    [&](ggml_context* ctx, int) {
                        return std::vector<ggml_tensor*>{
                            ggml_new_tensor_2d(ctx, wt, k, m),
                            ggml_new_tensor_2d(ctx, at, k, n)};
                    },
                    [&](ggml_context* ctx, int, const std::vector<ggml_tensor*>& lv) {
                        return ggml_mul_mat(ctx, lv[0], lv[1]);
                    },
                    /*round_f16_idx=*/0);
            };
            Built b32  = mk(GGML_TYPE_F32, GGML_TYPE_F32);
            Built b16  = mk(GGML_TYPE_F16, GGML_TYPE_F32);
            Built b16b = mk(GGML_TYPE_F16, GGML_TYPE_F16);
            double p50;
            const double t32  = run_per_op(be, b32,  s.rep, warmup, iters, &p50);
            const double t16  = run_per_op(be, b16,  s.rep, warmup, iters, &p50);
            const double t16b = run_per_op(be, b16b, s.rep, warmup, iters, &p50);
            const std::vector<float> v32 = readback(b32.y);
            const std::vector<float> v16 = readback(b16.y);
            const double rel = max_rel_diff(v32, v16);
            const double flops = 2.0 * (double)k * m * n;
            printf("    %-20s %4d %3d %8.3fms %8.3fms %8.3fms %7.1f %7.1f %7.2fx %9.2e\n",
                   s.tag, s.count, s.rep, t32, t16, t16b,
                   flops / (t32 / 1e3) / 1e12, flops / (t16 / 1e3) / 1e12,
                   t32 / t16, rel);
            tot32  += t32  * s.count;
            tot16  += t16  * s.count;
            tot16b += t16b * s.count;
            destroy(b32); destroy(b16); destroy(b16b);
        }
        printf("    weighted by the real node counts (96/24/24/4/1):\n");
        printf("      F32 w + F32 act   %8.3f ms   <- what Vulkan runs today\n", tot32);
        printf("      F16 w + F32 act   %8.3f ms   win %7.3f ms (%.2fx)\n",
               tot16, tot32 - tot16, tot32 / tot16);
        printf("      F16 w + F16 act   %8.3f ms   win %7.3f ms (%.2fx)  <- upper bound only\n",
               tot16b, tot32 - tot16b, tot32 / tot16b);
        printf("    profile rows these cover: 96 x 70.572 + 24 x 246.953 + 24 x 156.125"
               " + 4 x 60.672 + 1 x 144.384 = 16835.9 us\n");
    }

    // ---------------- G: ADD bandwidth ----------------
    // 221 of the 368 ADD nodes are {1024,1370}. If they already run at the
    // device ceiling the honest verdict is FALSIFIED and no bias-fusion lever
    // is attempted.
    if (strchr(only, 'G')) {
        printf("\n[G] ADD bandwidth (is the 221 x {1024,1370} row already at the ceiling?)\n");
        printf("    PER-OP times, n_rep independent copies per graph.\n");
        printf("    %-14s %4s %3s %10s %11s %10s %9s\n", "shape", "cnt", "rep",
               "min ms", "traffic MB", "GB/s", "vs ceil");
        struct AShape { int a; int b; int c; int count; int rep; const char* tag; };
        const AShape as[] = {
            {1024, 1370,  1, 221, 32, "1024x1370"},
            {4096, 1370,  1,  24, 16, "4096x1370"},
            {  74,   74, 256, 31, 32, "74x74x256"},
            { 148,  148, 128, 31, 16, "148x148x128"},
            { 296,  296,  64, 31, 16, "296x296x64"},
            { 592,  592,  32, 12,  8, "592x592x32"},
            {  37,   37, 1024, 12, 32, "37x37x1024"},
        };
        double tot = 0;
        for (const auto& s : as) {
            const int64_t ne0 = s.a, ne1 = s.b, ne2 = s.c;
            Built b = build_multi(be, 8, s.rep,
                [&](ggml_context* ctx, int) {
                    return std::vector<ggml_tensor*>{
                        ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne0, ne1, ne2, 1),
                        ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne0, ne1, ne2, 1)};
                },
                [&](ggml_context* ctx, int, const std::vector<ggml_tensor*>& lv) {
                    return ggml_add(ctx, lv[0], lv[1]);
                });
            double p50;
            const double t = run_per_op(be, b, s.rep, warmup, iters, &p50);
            const double nel = (double)ne0 * ne1 * ne2;
            const double traffic = 3.0 * nel * 4.0 / 1e6;  // 2R + 1W
            const double gbs = traffic / (t / 1e3) / 1e3;
            printf("    %-14s %4d %3d %9.3fms %10.1f %9.1f %8.2fx\n",
                   s.tag, s.count, s.rep, t, traffic, gbs,
                   ceiling_gbs > 0 ? gbs / ceiling_gbs : 0.0);
            tot += t * s.count;
            destroy(b);
        }
        printf("    weighted over the real counts: %8.3f ms\n", tot);
        printf("    profile ADD total is 6056.16 us over 368 nodes (221 of them"
               " {1024,1370}).\n");
    }

    // ---------------- H: FLASH_ATTN_EXT, F32 vs F16 K/V ----------------
    // 24 x {64,16,1370} = 5374.98 us (10.2%). Vulkan's whole graph is f32, so
    // K/V arrive as F32; CUDA's flash path converts them to F16 internally and
    // --f32-accuracy is the switch that turns that conversion off (moge3
    // report, "Where the moge3 f16 CUDA residual actually comes from").
    if (strchr(only, 'H')) {
        printf("\n[H] FLASH_ATTN_EXT {64,16,1370} x24: F32 K/V (Vulkan today) vs F16 K/V\n");
        printf("    PER-OP times, n_rep independent copies per graph.\n");
        const int64_t D = 64, N = 1370, H = 16;
        const int rep = 8;
        auto mk = [&](ggml_type kv) {
            return build_multi(be, 12, rep,
                [&](ggml_context* ctx, int) {
                    return std::vector<ggml_tensor*>{
                        ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, N, H, 1),
                        ggml_new_tensor_4d(ctx, kv,            D, N, H, 1),
                        ggml_new_tensor_4d(ctx, kv,            D, N, H, 1)};
                },
                [&](ggml_context* ctx, int, const std::vector<ggml_tensor*>& lv) {
                    return ggml_flash_attn_ext(ctx, lv[0], lv[1], lv[2], nullptr,
                                               1.0f / std::sqrt((float)D), 0.0f, 0.0f);
                });
        };
        Built b32 = mk(GGML_TYPE_F32);
        Built b16 = mk(GGML_TYPE_F16);
        double p50;
        const double t32 = run_per_op(be, b32, rep, warmup, iters, &p50);
        const double t16 = run_per_op(be, b16, rep, warmup, iters, &p50);
        const std::vector<float> v32 = readback(b32.y);
        const std::vector<float> v16 = readback(b16.y);
        const double rel = max_rel_diff(v32, v16);
        // 2 GEMMs of N*N*D per head: 2 * 2 * N * N * D * H
        const double flops = 4.0 * (double)N * N * D * H;
        printf("    %-10s %10s %10s %9s %10s\n", "kv dtype", "per-op ms",
               "GFLOPS", "ratio", "max rel");
        printf("    %-10s %9.3fms %10.1f %9s %10s\n", "f32 k/v", t32,
               flops / (t32 / 1e3) / 1e9, "-", "-");
        printf("    %-10s %9.3fms %10.1f %8.2fx %10.2e\n", "f16 k/v", t16,
               flops / (t16 / 1e3) / 1e9, t32 / t16, rel);
        printf("    weighted (24 nodes): f32 %8.3f ms -> f16 %8.3f ms  win %7.3f ms"
               " (%.2fx)\n", t32 * 24, t16 * 24, (t32 - t16) * 24, t32 / t16);
        printf("    profile row: 24 x 223.957 us = 5374.98 us\n");
        destroy(b32); destroy(b16);
    }

    // ---------------- I: IM2COL, the 28 nodes section D did not cover ----------------
    // Section D covers the 46 3x3 ConvStack shapes. The remaining 28 are 1x1
    // convs (a TRANSPOSING copy, not a gather) plus the patch-embed shape. A
    // 1x1 im2col moves src + dst bytes with no reuse at all, so the question
    // is whether it sits on the dispatch floor.
    if (strchr(only, 'I')) {
        printf("\n[I] IM2COL 1x1 convs + patch embed (28 nodes section D missed)\n");
        printf("    PER-OP times, n_rep independent copies per graph.\n");
        printf("    %-20s %4s %3s %9s %9s %8s %9s %9s\n", "shape", "cnt", "rep",
               "f32 ms", "f16 ms", "ratio", "f32 GB/s", "f16 GB/s");
        struct IShape { int K; int IC; int OW; int s; int count; int rep; const char* tag; };
        const IShape is[] = {
            {1, 1024,  37,  1,  7, 16, "1x1 IC1024 @37"},
            {1,   32, 592,  1,  6,  8, "1x1 IC32  @592"},
            {1,  256,  74,  1,  3, 16, "1x1 IC256 @74"},
            {1,  128, 148,  1,  3, 16, "1x1 IC128 @148"},
            {1,   64, 296,  1,  3, 16, "1x1 IC64  @296"},
            {1,    2, 592,  1,  1,  8, "1x1 IC2   @592"},
            {1,    2, 296,  1,  1, 16, "1x1 IC2   @296"},
            {1,    2, 148,  1,  1, 32, "1x1 IC2   @148"},
            {1,    2,  74,  1,  1, 32, "1x1 IC2   @74"},
            {14,   3,  37, 14,  1, 16, "14x14 IC3 @37"},
        };
        double tot32 = 0, tot16 = 0;
        for (const auto& s : is) {
            const int64_t K = s.K, IC = s.IC, OW = s.OW, OH = s.OW;
            const int64_t IW = (OW - 1) * s.s + K, IH = (OH - 1) * s.s + K;
            auto mk = [&](ggml_type dt) {
                return build_multi(be, 16, s.rep,
                    [&](ggml_context* ctx, int) {
                        return std::vector<ggml_tensor*>{
                            ggml_new_tensor_4d(ctx, GGML_TYPE_F32, K, K, IC, 1),
                            ggml_new_tensor_4d(ctx, GGML_TYPE_F32, IW, IH, IC, 1)};
                    },
                    [&](ggml_context* ctx, int, const std::vector<ggml_tensor*>& lv) {
                        return ggml_im2col(ctx, lv[0], lv[1], s.s, s.s, 0, 0, 1, 1, true, dt);
                    });
            };
            Built b32 = mk(GGML_TYPE_F32);
            Built b16 = mk(GGML_TYPE_F16);
            double p50;
            const double t32 = run_per_op(be, b32, s.rep, warmup, iters, &p50);
            const double t16 = run_per_op(be, b16, s.rep, warmup, iters, &p50);
            const size_t n_dst = (size_t)OW * OH * IC * K * K;
            printf("    %-20s %4d %3d %8.3fms %8.3fms %7.2fx %8.1f %8.1f\n",
                   s.tag, s.count, s.rep, t32, t16, t32 / t16,
                   (double)n_dst * 4 / (t32 / 1e3) / 1e9,
                   (double)n_dst * 2 / (t16 / 1e3) / 1e9);
            tot32 += t32 * s.count;
            tot16 += t16 * s.count;
            destroy(b32); destroy(b16);
        }
        printf("    weighted over these 27 nodes: f32 %8.3f ms -> f16 %8.3f ms"
               "  win %7.3f ms (%.2fx)\n", tot32, tot16, tot32 - tot16, tot32 / tot16);
        printf("    profile IM2COL total is 8195.01 us over 74 nodes; section D"
               " covers 46, this covers 27 of the rest.\n");
    }

    // ---------------- J: cast K/V to F16 + flash, the REAL cost of H ----------------
    // Section H measures an F16 K/V LEAF, i.e. a flash kernel that does no
    // conversion at all — which is not implementable, because K/V come out of
    // the qkv linear as F32 (ggml_mul_mat always returns F32). The production
    // graph would need an explicit ggml_cast on K and V, and that cast costs
    // 2 x (5.6 MB read + 2.8 MB write) = 16.8 MB per attention. H's 1.17x is
    // therefore an UPPER BOUND; this section measures the whole chain so the
    // verdict is on the number that would actually ship.
    if (strchr(only, 'J')) {
        printf("\n[J] FLASH_ATTN_EXT with an EXPLICIT ggml_cast of K/V to F16 (the shippable form of H)\n");
        printf("    PER-OP times, n_rep independent copies per graph, cast INCLUDED in the graph.\n");
        const int64_t D = 64, N = 1370, H = 16;
        const int rep = 8;
        Built bA = build_multi(be, 16, rep,
            [&](ggml_context* ctx, int) {
                return std::vector<ggml_tensor*>{
                    ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, N, H, 1),
                    ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, N, H, 1),
                    ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, N, H, 1)};
            },
            [&](ggml_context* ctx, int, const std::vector<ggml_tensor*>& lv) {
                return ggml_flash_attn_ext(ctx, lv[0], lv[1], lv[2], nullptr,
                                           1.0f / std::sqrt((float)D), 0.0f, 0.0f);
            });
        Built bB = build_multi(be, 24, rep,
            [&](ggml_context* ctx, int) {
                return std::vector<ggml_tensor*>{
                    ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, N, H, 1),
                    ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, N, H, 1),
                    ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, N, H, 1)};
            },
            [&](ggml_context* ctx, int, const std::vector<ggml_tensor*>& lv) {
                ggml_tensor* k16 = ggml_cast(ctx, lv[1], GGML_TYPE_F16);
                ggml_tensor* v16 = ggml_cast(ctx, lv[2], GGML_TYPE_F16);
                return ggml_flash_attn_ext(ctx, lv[0], k16, v16, nullptr,
                                           1.0f / std::sqrt((float)D), 0.0f, 0.0f);
            });
        double p50;
        const double tA = run_per_op(be, bA, rep, warmup, iters, &p50);
        const double tB = run_per_op(be, bB, rep, warmup, iters, &p50);
        const std::vector<float> vA = readback(bA.y);
        const std::vector<float> vB = readback(bB.y);
        const double rel = max_rel_diff(vA, vB);
        printf("    %-26s %10s %10s\n", "arm", "per-op ms", "max rel");
        printf("    %-26s %9.3fms %10s\n", "f32 k/v (production)", tA, "-");
        printf("    %-26s %9.3fms %10.2e\n", "cast + f16 k/v", tB, rel);
        printf("    weighted (24 nodes): %8.3f ms -> %8.3f ms  win %7.3f ms (%.3fx)\n",
               tA * 24, tB * 24, (tA - tB) * 24, tA / tB);
        printf("    H measured the same kernel with F16 LEAVES (no cast): 1.17x."
               " The difference\n    between H and J is the cast, and it is the"
               " whole verdict.\n");
        destroy(bA); destroy(bB);
    }

    // ---------------- K: encoder linears, Vulkan vs CUDA, accumulate mode ----
    // ROUND 3 (2026-12-11). The Vulkan/CUDA gap is 1.188x (moge3) and the
    // 2026-12-11 Vulkan per-node profile (arm A, min-of-8) puts 13.63 ms of the
    // 47.8 ms sum-of-mins into the 149 encoder mul_mats, while an nsys kernel
    // profile of the CUDA run puts the whole GEMM family at 14.75 ms per
    // inference. This section measures the SAME shapes on BOTH backends with
    // the dtype each one actually runs, so the accumulate-mode cost is a number
    // instead of an inference from the gate:
    //   vk  F32 w                what Vulkan ran before round 2
    //   vk  F16 w, FP16 acc      the fast f16acc pipeline (gate FAIL, pitfall #60)
    //   vk  F16 w, FP32 acc      the SHIPPED arm (ggml_prec_set_acc)
    //   cuda F16 w, COMPUTE_32F  the SHIPPED CUDA arm (MAPGGML_F16_GEMM_ACC32=1)
    //   cuda F32 w               CUDA's pre-f16-native arm, for the TF32 floor
    // The F32 arms are filled with fp16-rounded values (round_f16_idx = 0) so
    // the max-rel column isolates the GEMM's INTERNAL precision.
    if (strchr(only, 'K')) {
        ggml_backend_t bec = ggml_backend_cuda_init(0);
        if (!bec) {
            printf("\n[K] CUDA backend unavailable, section skipped\n");
        } else {
            printf("\n[K] encoder linears: Vulkan vs CUDA, and the accumulate mode\n");
            printf("    backend cuda: %s\n", ggml_backend_name(bec));
            printf("    MAPGGML_F16_GEMM_ACC32=%s (production sets it in "
                   "configure_backend_env)\n",
                   getenv("MAPGGML_F16_GEMM_ACC32") ? "1" : "<unset>");
            struct LShape { int k; int m; int n; int count; const char* tag; };
            const LShape ls[] = {
                {1024, 1024, 1370, 96, "qkv/proj 1024x1024"},
                {4096, 1024, 1370, 24, "fc1 4096->1024"},
                {1024, 4096, 1370, 24, "fc2 1024->4096"},
                {1024, 1369, 1024,  4, "neck 1024x1369"},
            };
            const int rep = 8;
            const double floor_vk = measure_floor(be, warmup, iters);
            const double floor_cu = measure_floor(bec, warmup, iters);
            Built flush_vk = build_flush(be);
            Built flush_cu = build_flush(bec);
            printf("    L2 flush: %s (256 MB add computed untimed before every timed\n"
                   "    iteration; MAPGGML_BENCH_NO_L2_FLUSH=1 is the control arm)\n",
                   getenv("MAPGGML_BENCH_NO_L2_FLUSH") ? "OFF" : "ON");
            printf("    per-graph floor: vk %.4f ms   cu %.4f ms   (subtracted below;\n"
                   "    at n_rep=%d that is %.1f us (vk) / %.1f us (cu) per op)\n",
                   floor_vk, floor_cu, rep, floor_vk / rep * 1e3, floor_cu / rep * 1e3);
            double w[5] = {0, 0, 0, 0, 0};
            printf("    %-20s %4s %9s %9s %9s %9s %9s   %s\n", "shape", "cnt",
                   "vk f32", "vk f16a16", "vk f16a32", "cu f16env", "cu f32",
                   "max rel vk f16a32 vs vk f32");
            for (const auto& s : ls) {
                const int64_t k = s.k, m = s.m, n = s.n;
                auto mk = [&](ggml_context* ctx, int i, ggml_type wt) {
                    ggml_tensor* wgt = ggml_new_tensor_2d(ctx, wt, k, m);
                    ggml_tensor* act = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
                    (void)i;
                    return std::vector<ggml_tensor*>{wgt, act};
                };
                auto op = [&](ggml_context* ctx, int i,
                              const std::vector<ggml_tensor*>& lv, bool acc32) {
                    (void)i;
                    ggml_tensor* r = ggml_mul_mat(ctx, lv[0], lv[1]);
                    if (acc32) ggml_prec_set_acc(r, GGML_PREC_F32);
                    return r;
                };
                Built b32 = build_multi(be, 8, rep,
                    [&](ggml_context* ctx, int i) { return mk(ctx, i, GGML_TYPE_F32); },
                    [&](ggml_context* ctx, int i, const std::vector<ggml_tensor*>& lv) {
                        return op(ctx, i, lv, false); }, 0);
                Built b16a16 = build_multi(be, 8, rep,
                    [&](ggml_context* ctx, int i) { return mk(ctx, i, GGML_TYPE_F16); },
                    [&](ggml_context* ctx, int i, const std::vector<ggml_tensor*>& lv) {
                        return op(ctx, i, lv, false); }, -1);
                Built b16a32 = build_multi(be, 8, rep,
                    [&](ggml_context* ctx, int i) { return mk(ctx, i, GGML_TYPE_F16); },
                    [&](ggml_context* ctx, int i, const std::vector<ggml_tensor*>& lv) {
                        return op(ctx, i, lv, true); }, -1);
                Built c16a32 = build_multi(bec, 8, rep,
                    [&](ggml_context* ctx, int i) { return mk(ctx, i, GGML_TYPE_F16); },
                    [&](ggml_context* ctx, int i, const std::vector<ggml_tensor*>& lv) {
                        // PRODUCTION: the builder's vk_f16_acc32() hook is
                        // Vulkan-only, so on CUDA the FP32 accumulate comes from
                        // MAPGGML_F16_GEMM_ACC32 alone. Section Q measured that
                        // ALSO calling ggml_prec_set_acc(r, GGML_PREC_F32) on top
                        // of the env makes this GEMM 1.48x SLOWER (0.0628 vs
                        // 0.0424 ms), so the first version of this section
                        // overstated the CUDA arm by that factor.
                        return op(ctx, i, lv, false); }, -1);
                Built c32 = build_multi(bec, 8, rep,
                    [&](ggml_context* ctx, int i) { return mk(ctx, i, GGML_TYPE_F32); },
                    [&](ggml_context* ctx, int i, const std::vector<ggml_tensor*>& lv) {
                        return op(ctx, i, lv, false); }, 0);

                double p50;
                const double fv = floor_vk / rep, fc = floor_cu / rep;
                const double t32    = run_flushed(be,  b32,    flush_vk, rep, warmup, iters, &p50) - fv;
                const double t16a16 = run_flushed(be,  b16a16, flush_vk, rep, warmup, iters, &p50) - fv;
                const double t16a32 = run_flushed(be,  b16a32, flush_vk, rep, warmup, iters, &p50) - fv;
                const double tc16   = run_flushed(bec, c16a32, flush_cu, rep, warmup, iters, &p50) - fc;
                const double tc32   = run_flushed(bec, c32,    flush_cu, rep, warmup, iters, &p50) - fc;

                const double rel = max_rel_diff(readback(b32.y), readback(b16a32.y));

                printf("    %-20s %4d %8.3fms %8.3fms %8.3fms %8.3fms %8.3fms   %.2e\n",
                       s.tag, s.count, t32, t16a16, t16a32, tc16, tc32, rel);
                w[0] += t32    * s.count;
                w[1] += t16a16 * s.count;
                w[2] += t16a32 * s.count;
                w[3] += tc16   * s.count;
                w[4] += tc32   * s.count;
                destroy(b32); destroy(b16a16); destroy(b16a32);
                destroy(c16a32); destroy(c32);
            }
            printf("    weighted by the real node counts (96/24/24/4):\n");
            printf("      vk  F32 w                 %8.3f ms   (round-1 behaviour)\n", w[0]);
            printf("      vk  F16 w, FP16 accumulate %8.3f ms   (%.3fx, gate FAIL)\n",
                   w[1], w[0] / w[1]);
            printf("      vk  F16 w, FP32 accumulate %8.3f ms   (%.3fx, SHIPPED)\n",
                   w[2], w[0] / w[2]);
            printf("      cuda F16 w, env only      %8.3f ms   (%.3fx, SHIPPED)\n",
                   w[3], w[0] / w[3]);
            printf("      cuda F32 w                %8.3f ms   (%.3fx)\n",
                   w[4], w[0] / w[4]);
            printf("      vk FP32-acc vs cuda FP32-acc: %.3fx  (%.3f ms over the 149 nodes)\n",
                   w[2] / w[3], w[2] - w[3]);
            printf("      the FP32 accumulate costs vk %.3f ms of the %.3f ms the "
                   "FP16-accumulate\n      arm would save (%.1f%% of it)\n",
                   w[2] - w[1], w[0] - w[1], 100.0 * (w[2] - w[1]) / (w[0] - w[1]));
            destroy(flush_vk); destroy(flush_cu);
            ggml_backend_free(bec);
        }
    }

    // ---------------- L: the full conv (im2col F16 dst + GEMM + tail), vk vs cu -
    // WHY: this section was written when the encoder linears were believed NOT
    // to be the Vulkan gap. That premise is FALSE and the number behind it is
    // superseded: the "Vulkan FP32-accumulate F16 is 0.896x of CUDA's" figure
    // came from a CUDA arm that also called ggml_prec_set_acc(F32) on top of
    // MAPGGML_F16_GEMM_ACC32, which is 1.48x slower than production (AGENTS.md
    // #64) and inverted the headline. RESULTS.md 19.5's corrected microbench
    // says 1.348x; the in-situ device timestamps (RESULTS.md 23.1) measure the
    // same nodes at 1.548x and put MUL_MAT dst={1024,1370} at 45 % of the whole
    // Vulkan/CUDA gap — the single largest contributor in the graph.
    // Do NOT read this section as evidence that the linears are fine. What the
    // microbench measures is the kernel's independent throughput, not the node's
    // occupancy inside the production dependency graph; tests/mb_protocol_bench.cpp
    // shows the two differ by 7.6x per node and that the V/C ratio flips from
    // 1.417 to 0.877 depending only on the dependency topology. A microbench
    // may verify a kernel change (same protocol on both arms); it may not decide
    // which family carries the gap (RESULTS.md 23.5, AGENTS.md #87).
    // The remaining Vulkan-vs-CUDA difference measured HERE is the conv path,
    // whose GEMM has a different shape family (huge m, tiny n) and whose src0
    // is the F16 im2col dst on BOTH backends. This measures the WHOLE
    // production chain on both, in one process, production options:
    //   im2col(F32 in -> F16 dst) -> mul_mat(F16 {k,m}, F16 {k,n}) -> reshape
    // Shapes are the 4 real ConvStack rows from the dot graph / perf logger.
    if (strchr(only, 'L')) {
        ggml_backend_t bec = ggml_backend_cuda_init(0);
        if (!bec) {
            printf("\n[L] CUDA backend unavailable, section skipped\n");
        } else {
            printf("\n[L] full conv (im2col F16 dst + GEMM + tail), Vulkan vs CUDA\n");
            struct CShape { int W; int IC; int OC; int count; const char* tag; };
            const CShape cs[] = {
                {148, 128, 128, 14, "lvl2 148x148x128"},
                {296,  64,  64, 14, "lvl1 296x296x64"},
                { 74, 256, 256, 14, "lvl3 74x74x256"},
                {592,  64,  32,  4, "lvl0 592x592x64->32"},
            };
            const double floor_vk = measure_floor(be, warmup, iters);
            const double floor_cu = measure_floor(bec, warmup, iters);
            Built flush_vk = build_flush(be);
            Built flush_cu = build_flush(bec);
            printf("    L2 flush: %s\n",
                   getenv("MAPGGML_BENCH_NO_L2_FLUSH") ? "OFF" : "ON");
            printf("    per-graph floor: vk %.4f ms   cu %.4f ms (n_rep=1, subtracted)\n",
                   floor_vk, floor_cu);
            double wv = 0, wc = 0, wi = 0, wg = 0;
            printf("    %-22s %4s %10s %10s %8s %10s %10s\n",
                   "shape", "cnt", "vk conv ms", "cu conv ms", "vk/cu",
                   "vk im2col", "vk gemm");
            for (const auto& s : cs) {
                const int64_t W = s.W, H = s.W, IC = s.IC, OC = s.OC;
                const int64_t IW = W + 2, IH = H + 2;
                auto mk_leaves = [&](ggml_context* ctx, int i) {
                    (void)i;
                    ggml_tensor* kw = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 3, 3, IC, 1);
                    ggml_tensor* in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, IW, IH, IC, 1);
                    ggml_tensor* w16 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, IC * 9, OC);
                    return std::vector<ggml_tensor*>{kw, in, w16};
                };
                auto mk_conv = [&](ggml_context* ctx, int i,
                                   const std::vector<ggml_tensor*>& lv) {
                    (void)i;
                    ggml_tensor* im = ggml_im2col(ctx, lv[0], lv[1], 1, 1, 0, 0, 1, 1,
                                                  true, GGML_TYPE_F16);
                    ggml_tensor* r = ggml_mul_mat(
                        ctx,
                        ggml_reshape_2d(ctx, im, im->ne[0],
                                        im->ne[3] * im->ne[2] * im->ne[1]),
                        lv[2]);
                    return ggml_reshape_4d(ctx, r, im->ne[1], im->ne[2], OC, 1);
                };
                auto mk_im = [&](ggml_context* ctx, int i,
                                 const std::vector<ggml_tensor*>& lv) {
                    (void)i;
                    return ggml_im2col(ctx, lv[0], lv[1], 1, 1, 0, 0, 1, 1,
                                       true, GGML_TYPE_F16);
                };
                auto mk_gemm = [&](ggml_context* ctx, int i,
                                   const std::vector<ggml_tensor*>& lv) {
                    (void)i;
                    ggml_tensor* a = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, IC * 9, W * H);
                    ggml_tensor* b = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, IC * 9, OC);
                    ggml_tensor* r = ggml_mul_mat(ctx, a, b);
                    return r;
                };

                Built bv = build_multi(be, 12, 1, mk_leaves, mk_conv, -1);
                Built bc = build_multi(bec, 12, 1, mk_leaves, mk_conv, -1);
                Built bi = build_multi(be, 12, 1, mk_leaves, mk_im, -1);
                Built bg = build_multi(be, 12, 1,
                    [&](ggml_context* ctx, int i) {
                        (void)i;
                        ggml_tensor* a = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, IC * 9, W * H);
                        ggml_tensor* b = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, IC * 9, OC);
                        return std::vector<ggml_tensor*>{a, b};
                    },
                    mk_gemm, -1);

                double p50;
                const double tv = run_flushed(be,  bv, flush_vk, 1, warmup, iters, &p50) - floor_vk;
                const double tc = run_flushed(bec, bc, flush_cu, 1, warmup, iters, &p50) - floor_cu;
                const double ti = run_flushed(be,  bi, flush_vk, 1, warmup, iters, &p50) - floor_vk;
                const double tg = run_flushed(be,  bg, flush_vk, 1, warmup, iters, &p50) - floor_vk;
                printf("    %-22s %4d %9.3fms %9.3fms %7.2fx %9.3fms %9.3fms\n",
                       s.tag, s.count, tv, tc, tv / tc, ti, tg);
                wv += tv * s.count;
                wc += tc * s.count;
                wi += ti * s.count;
                wg += tg * s.count;
                destroy(bv); destroy(bc); destroy(bi); destroy(bg);
            }
            printf("    weighted by the real node counts (14/14/14/4):\n");
            printf("      vk full conv   %8.3f ms   (im2col alone %8.3f, gemm alone %8.3f)\n",
                   wv, wi, wg);
            printf("      cu full conv   %8.3f ms\n", wc);
            printf("      vk / cu        %8.3fx  (%+.3f ms over the 46 convs)\n",
                   wv / wc, wv - wc);
            destroy(flush_vk); destroy(flush_cu);
            ggml_backend_free(bec);
        }
    }

    // ---------------- M: per-node dispatch cost, Vulkan vs CUDA --------------
    // WHY: sections K and L measure the two GEMM families and find Vulkan at
    // 0.896x (encoder) and 1.082x (conv) of CUDA, and the per-op profiles agree
    // on the copy/elementwise rows within ~1 ms. Their sum does NOT reproduce
    // the 1.188x end-to-end gap, which is exactly what a per-NODE cost looks
    // like: the perf logger syncs every node (so it cannot see it) and a
    // microbench with N copies in ONE graph amortises it away.
    // This measures the slope directly: N tiny ops on a 256-byte tensor, so the
    // arithmetic is free and only the dispatch is left. Both a serial chain
    // (dependency) and independent ops (no dependency) are measured.
    if (strchr(only, 'M')) {
        ggml_backend_t bec = ggml_backend_cuda_init(0);
        if (!bec) {
            printf("\n[M] CUDA backend unavailable, section skipped\n");
        } else {
            printf("\n[M] per-node dispatch cost: N tiny ops on a {8,8,1,1} tensor\n");
            printf("    %-12s %8s %12s %12s %10s\n", "layout", "N",
                   "vk ms", "cu ms", "vk us/node");
            const int Ns[] = {256, 512, 1024, 2048};
            for (int mode = 0; mode < 2; mode++) {
                for (int N : Ns) {
                    auto mk = [&](ggml_context* ctx, int i) {
                        (void)i;
                        ggml_tensor* a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 8, 8, 1, 1);
                        return std::vector<ggml_tensor*>{a};
                    };
                    auto mk_op = [&](ggml_context* ctx, int i,
                                     const std::vector<ggml_tensor*>& lv) {
                        if (mode == 0) {
                            // independent: one add of the leaf with itself
                            (void)i;
                            return ggml_add(ctx, lv[0], lv[0]);
                        }
                        // serial: every rep consumes the previous rep's output,
                        // built by the caller below via the chain tensor
                        return ggml_add(ctx, lv[0], lv[0]);
                    };
                    double tv = 0, tc = 0;
                    if (mode == 0) {
                        Built bv = build_multi(be, 4, N, mk, mk_op, -1);
                        Built bc = build_multi(bec, 4, N, mk, mk_op, -1);
                        double p50;
                        tv = run_per_op(be, bv, 1, 3, 10, &p50);
                        tc = run_per_op(bec, bc, 1, 3, 10, &p50);
                        destroy(bv); destroy(bc);
                    } else {
                        auto mk_chain = [&](ggml_backend_t b) {
                            Built r;
                            ggml_init_params ip = {
                                ggml_tensor_overhead() * (size_t)(N + 8) + ggml_graph_overhead(),
                                nullptr, true};
                            r.ctx = ggml_init(ip);
                            ggml_tensor* x = ggml_new_tensor_4d(r.ctx, GGML_TYPE_F32, 8, 8, 1, 1);
                            r.leaves.push_back(x);
                            ggml_tensor* y = x;
                            for (int i = 0; i < N; i++) y = ggml_add(r.ctx, y, x);
                            r.y = y;
                            ggml_set_output(r.y);
                            r.gf = ggml_new_graph(r.ctx);
                            ggml_build_forward_expand(r.gf, r.y);
                            for (ggml_tensor* t : r.leaves) {
                                ggml_set_input(t);
                                ggml_backend_buffer_t buf = ggml_backend_alloc_buffer(
                                    b, ggml_nbytes(t));
                                ggml_backend_tensor_alloc(buf, t,
                                    ggml_backend_buffer_get_base(buf));
                                r.bufs.push_back(buf);
                                fill_det(t);
                            }
                            r.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(b));
                            ggml_gallocr_alloc_graph(r.alloc, r.gf);
                            return r;
                        };
                        Built bv = mk_chain(be);
                        Built bc = mk_chain(bec);
                        double p50;
                        tv = run_per_op(be, bv, 1, 3, 10, &p50);
                        tc = run_per_op(bec, bc, 1, 3, 10, &p50);
                        destroy(bv); destroy(bc);
                    }
                    printf("    %-12s %8d %11.3fms %11.3fms %10.3f\n",
                           mode == 0 ? "independent" : "serial", N, tv, tc,
                           tv * 1000.0 / N);
                }
            }
            printf("    (moge3's Vulkan graph has 2058 nodes of which ~1050 are real\n");
            printf("     compute nodes; the rest are reshape/view/permute no-ops)\n");
            ggml_backend_free(bec);
        }
    }

    // ---------------- N: every remaining moge3 op family, Vulkan vs CUDA ----
    // ROUND 3 (2026-12-11/12). K puts the 149 encoder linears at 0.826x of CUDA
    // and L puts the 46 ConvStack convs at 1.010x, so the two GEMM families are
    // NOT the 1.188x gap -- together they are ~2.6 ms in Vulkan's FAVOUR. This
    // section measures every remaining op family of the real moge3 graph on
    // BOTH backends with the SAME method, so the residual is a sum of measured
    // per-op deltas instead of a profile share.
    //
    // SHAPES: read back from `vggt-cli --dot /tmp/moge3_vk0011.dot` with
    // benchmarks/results/moge3/vk0011_ab/dot_op_census.py --edges (landed next
    // to this bench; its node total, 1052, equals the perf logger's 1052).
    // The dot LEAF printer only prints ne[0], ne[1] (ggml.c:7933), so a leaf
    // shown as "[2, 2]" is the 4-D conv_transpose kernel {2,2,Cout,Cin}; Cout and
    // Cin come from the perf-logger row `M=Cout=..., K=Cin*KW*KH=...`.
    //
    // Every arm subtracts the measured per-graph floor (measure_floor) and uses
    // n_rep independent copies per graph, so the floor is amortised AND the
    // command-buffer overlap production has is preserved.
    if (strchr(only, 'N')) {
        ggml_backend_t bec = ggml_backend_cuda_init(0);
        if (!bec) {
            printf("\n[N] CUDA backend unavailable, section skipped\n");
        } else {
            const double floor_vk = measure_floor(be, warmup, iters);
            const double floor_cu = measure_floor(bec, warmup, iters);
            Built flush_vk = build_flush(be);
            Built flush_cu = build_flush(bec);
            printf("\n[N] every remaining moge3 op family, Vulkan vs CUDA\n");
            printf("    L2 flush: %s (section P proved the un-flushed n_rep=4 numbers\n"
                   "    are L2-resident and physically impossible)\n",
                   getenv("MAPGGML_BENCH_NO_L2_FLUSH") ? "OFF" : "ON");
            printf("    per-graph floor: vk %.4f ms   cu %.4f ms (subtracted per copy)\n",
                   floor_vk, floor_cu);
            printf("    %-16s %-34s %4s %10s %10s %8s %10s\n", "op", "shape",
                   "cnt", "vk ms", "cu ms", "vk/cu", "vk-cu ms");

            double tot_v = 0, tot_c = 0;
            auto pair = [&](int rep, double* tv, double* tc,
                            const std::function<std::vector<ggml_tensor*>(ggml_context*, int)>& mk_leaves,
                            const std::function<ggml_tensor*(ggml_context*, int, const std::vector<ggml_tensor*>&)>& mk_op) {
                Built bv = build_multi(be,  24, rep, mk_leaves, mk_op, -1);
                Built bc = build_multi(bec, 24, rep, mk_leaves, mk_op, -1);
                double p50;
                *tv = run_flushed(be,  bv, flush_vk, rep, warmup, iters, &p50) - floor_vk / rep;
                *tc = run_flushed(bec, bc, flush_cu, rep, warmup, iters, &p50) - floor_cu / rep;
                destroy(bv); destroy(bc);
            };
            auto emit = [&](const char* op, const char* tag, int count,
                            double tv, double tc) {
                printf("    %-16s %-34s %4d %9.3fms %9.3fms %7.3fx %+9.3fms\n",
                       op, tag, count, tv * count, tc * count, tv / tc,
                       (tv - tc) * count);
                tot_v += tv * count;
                tot_c += tc * count;
            };

            // ---- N1 FLASH_ATTN_EXT, 24 x {64,1370,16,1} q/k/v, mask = null --
            {
                const int64_t D = 64, T = 1370, H = 16;
                double tv, tc;
                pair(4, &tv, &tc,
                    [&](ggml_context* ctx, int) {
                        return std::vector<ggml_tensor*>{
                            ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, T, H, 1),
                            ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, T, H, 1),
                            ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, T, H, 1)};
                    },
                    [&](ggml_context* ctx, int, const std::vector<ggml_tensor*>& lv) {
                        return ggml_flash_attn_ext(ctx, lv[0], lv[1], lv[2], nullptr,
                                                   1.0f / std::sqrt((float)D), 0.0f, 0.0f);
                    });
                emit("FLASH_ATTN_EXT", "q/k/v {64,1370,16}, no mask", 24, tv, tc);
            }

            // ---- N2 CONV_TRANSPOSE_2D, 12 nodes ---------------------------
            {
                struct CT { int64_t Cin, Cout, W; int count; const char* tag; };
                const CT cs[] = {
                    {1024, 256,  37, 4, "k{2,2,256,1024} in{37,37,1024}"},
                    { 256, 128,  74, 4, "k{2,2,128,256} in{74,74,256}"},
                    { 128,  64, 148, 4, "k{2,2,64,128} in{148,148,128}"},
                };
                for (const auto& s : cs) {
                    double tv, tc;
                    pair(4, &tv, &tc,
                        [&](ggml_context* ctx, int) {
                            return std::vector<ggml_tensor*>{
                                ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 2, s.Cout, s.Cin),
                                ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.W, s.W, s.Cin, 1)};
                        },
                        [&](ggml_context* ctx, int, const std::vector<ggml_tensor*>& lv) {
                            return ggml_conv_transpose_2d_p0(ctx, lv[0], lv[1], 2);
                        });
                    emit("CONV_TRANSPOSE_2D", s.tag, s.count, tv, tc);
                }
            }

            // ---- N3 the elementwise / copy family -------------------------
            {
                struct AS { int64_t d0, d1, d2, b0, b1, b2; int count; const char* tag; };
                const AS as[] = {
                    {1024, 1370, 1, 1024, 1, 1, 172, "[1024,1370]+[1024,1]"},
                    {1024, 1370, 1, 1024, 1370, 1, 49, "[1024,1370]+[1024,1370]"},
                    {4096, 1370, 1, 4096, 1, 1, 24, "[4096,1370]+[4096,1]"},
                    {  74,   74, 256, 1, 1, 256, 22, "[74,74,256]+[1,1,256]"},
                    { 148,  148, 128, 1, 1, 128, 22, "[148,148,128]+[1,1,128]"},
                    { 296,  296,  64, 1, 1,  64, 22, "[296,296,64]+[1,1,64]"},
                    {  37,   37, 1024, 1, 1, 1024, 9, "[37,37,1024]+[1,1,1024]"},
                    {  74,   74, 256, 74, 74, 256, 9, "[74,74,256]+[74,74,256]"},
                    { 148,  148, 128, 148, 148, 128, 9, "[148,148,128]+[148,148,128]"},
                    { 296,  296,  64, 296, 296, 64, 9, "[296,296,64]+[296,296,64]"},
                    { 592,  592,  32, 1, 1,  32,  8, "[592,592,32]+[1,1,32]"},
                    { 592,  592,  32, 592, 592, 32, 4, "[592,592,32]+[592,592,32]"},
                    {  37,   37, 1024, 37, 37, 1024, 3, "[37,37,1024]+[37,37,1024]"},
                    { 592,  592,   3, 1, 1,   3,  2, "[592,592,3]+[1,1,3]"},
                    {1024,    1,   1, 1024, 1, 1,  2, "[1024,1]+[1024,1]"},
                    { 592,  592,   1, 1, 1,   1,  1, "[592,592]+[1,1]"},
                    {   1,    1,   1, 1, 1,   1,  1, "[1,1]+[1,1]"},
                };
                for (const auto& s : as) {
                    double tv, tc;
                    pair(4, &tv, &tc,
                        [&](ggml_context* ctx, int) {
                            return std::vector<ggml_tensor*>{
                                ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.d0, s.d1, s.d2, 1),
                                ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.b0, s.b1, s.b2, 1)};
                        },
                        [&](ggml_context* ctx, int, const std::vector<ggml_tensor*>& lv) {
                            return ggml_add(ctx, lv[0], lv[1]);
                        });
                    emit("ADD", s.tag, s.count, tv, tc);
                }
            }
            {
                double tv, tc;
                pair(4, &tv, &tc,
                    [&](ggml_context* ctx, int) {
                        return std::vector<ggml_tensor*>{
                            ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1024, 1370, 1, 1),
                            ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1024, 1, 1, 1)};
                    },
                    [&](ggml_context* ctx, int, const std::vector<ggml_tensor*>& lv) {
                        return ggml_mul(ctx, lv[0], lv[1]);
                    });
                emit("MUL", "[1024,1370]*[1024,1]", 100, tv, tc);
            }
            {
                double tv, tc;
                pair(4, &tv, &tc,
                    [&](ggml_context* ctx, int) {
                        return std::vector<ggml_tensor*>{
                            ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1024, 1370, 1, 1)};
                    },
                    [&](ggml_context* ctx, int, const std::vector<ggml_tensor*>& lv) {
                        return ggml_norm(ctx, lv[0], 1e-5f);
                    });
                emit("NORM", "[1024,1370] eps 1e-5", 52, tv, tc);
            }
            {
                double tv, tc;
                pair(4, &tv, &tc,
                    [&](ggml_context* ctx, int) {
                        return std::vector<ggml_tensor*>{
                            ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4096, 1370, 1, 1)};
                    },
                    [&](ggml_context* ctx, int, const std::vector<ggml_tensor*>& lv) {
                        return ggml_gelu(ctx, lv[0]);
                    });
                emit("GELU_ERF", "[4096,1370]", 24, tv, tc);
            }
            {
                struct RS { int64_t d0, d1, d2; int count; const char* tag; };
                const RS rs[] = {
                    {  74,   74, 256, 10, "[74,74,256]"},
                    { 148,  148, 128, 10, "[148,148,128]"},
                    { 296,  296,  64, 10, "[296,296,64]"},
                    {1024,    1,   1,  2, "[1024,1]"},
                };
                for (const auto& s : rs) {
                    double tv, tc;
                    pair(4, &tv, &tc,
                        [&](ggml_context* ctx, int) {
                            return std::vector<ggml_tensor*>{
                                ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.d0, s.d1, s.d2, 1)};
                        },
                        [&](ggml_context* ctx, int, const std::vector<ggml_tensor*>& lv) {
                            return ggml_relu(ctx, lv[0]);
                        });
                    emit("RELU", s.tag, s.count, tv, tc);
                }
            }
            {
                struct PS { int64_t W, C; int count; const char* tag; };
                const PS ps[] = {
                    { 74, 256, 14, "[74,74,256]->[76,76,256]"},
                    {148, 128, 14, "[148,148,128]->[150,150,128]"},
                    {296,  64, 14, "[296,296,64]->[298,298,64]"},
                    {592,  64,  4, "[592,592,64]->[594,594,64]"},
                };
                for (const auto& s : ps) {
                    double tv, tc;
                    pair(4, &tv, &tc,
                        [&](ggml_context* ctx, int) {
                            return std::vector<ggml_tensor*>{
                                ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.W, s.W, s.C, 1)};
                        },
                        [&](ggml_context* ctx, int, const std::vector<ggml_tensor*>& lv) {
                            return ggml_pad_ext_replicate(ctx, lv[0], 1, 1, 1, 1, 0, 0, 0, 0);
                        });
                    emit("PAD", s.tag, s.count, tv, tc);
                }
            }
            {
                struct US { int64_t iw, ih, C, ow, oh; int count; const char* tag; };
                const US us[] = {
                    {296, 296, 64, 592, 592, 4, "[296,296,64]->[592,592,64] bil"},
                    {592, 592,  3, 518, 518, 2, "[592,592,3]->[518,518,3] bil"},
                    {592, 592,  1, 518, 518, 1, "[592,592,1]->[518,518,1] bil"},
                };
                for (const auto& s : us) {
                    double tv, tc;
                    pair(4, &tv, &tc,
                        [&](ggml_context* ctx, int) {
                            return std::vector<ggml_tensor*>{
                                ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.iw, s.ih, s.C, 1)};
                        },
                        [&](ggml_context* ctx, int, const std::vector<ggml_tensor*>& lv) {
                            return ggml_interpolate(ctx, lv[0], s.ow, s.oh, s.C, 1,
                                                    GGML_SCALE_MODE_BILINEAR);
                        });
                    emit("UPSCALE", s.tag, s.count, tv, tc);
                }
            }
            {
                // the 72 big CONTs are cont(permute({64,16,1370,1}, 0,2,1,3)); the
                // other 15 are small, their permute is not needed at this size
                double tv, tc;
                pair(4, &tv, &tc,
                    [&](ggml_context* ctx, int) {
                        return std::vector<ggml_tensor*>{
                            ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 16, 1370, 1)};
                    },
                    [&](ggml_context* ctx, int, const std::vector<ggml_tensor*>& lv) {
                        return ggml_cont(ctx, ggml_permute(ctx, lv[0], 0, 2, 1, 3));
                    });
                emit("CONT", "permute{64,16,1370}->{64,1370,16}", 72, tv, tc);
                pair(4, &tv, &tc,
                    [&](ggml_context* ctx, int) {
                        return std::vector<ggml_tensor*>{
                            ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1024, 37, 37, 1)};
                    },
                    [&](ggml_context* ctx, int, const std::vector<ggml_tensor*>& lv) {
                        return ggml_cont(ctx, ggml_permute(ctx, lv[0], 0, 2, 1, 3));
                    });
                emit("CONT", "permute{1024,37,37}->{37,37,1024}", 9, tv, tc);
                pair(4, &tv, &tc,
                    [&](ggml_context* ctx, int) {
                        return std::vector<ggml_tensor*>{
                            ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1024, 1369, 1, 1)};
                    },
                    [&](ggml_context* ctx, int, const std::vector<ggml_tensor*>& lv) {
                        return ggml_cont(ctx, ggml_permute(ctx, lv[0], 0, 2, 1, 3));
                    });
                emit("CONT", "permute{1024,1369}->{1369,1024}", 4, tv, tc);
                pair(4, &tv, &tc,
                    [&](ggml_context* ctx, int) {
                        return std::vector<ggml_tensor*>{
                            ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1024, 1, 1, 1)};
                    },
                    [&](ggml_context* ctx, int, const std::vector<ggml_tensor*>& lv) {
                        return ggml_cont(ctx, lv[0]);
                    });
                emit("CONT", "[1024,1]", 1, tv, tc);
            }
            {
                double tv, tc;
                pair(4, &tv, &tc,
                    [&](ggml_context* ctx, int) {
                        return std::vector<ggml_tensor*>{
                            ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1024, 1, 1, 1),
                            ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1024, 1369, 1, 1)};
                    },
                    [&](ggml_context* ctx, int, const std::vector<ggml_tensor*>& lv) {
                        return ggml_concat(ctx, lv[0], lv[1], 1);
                    });
                emit("CONCAT", "[1024,1]+[1024,1369] dim1", 1, tv, tc);
                pair(4, &tv, &tc,
                    [&](ggml_context* ctx, int) {
                        return std::vector<ggml_tensor*>{
                            ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 37, 37, 1024, 1),
                            ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 37, 37, 1, 1)};
                    },
                    [&](ggml_context* ctx, int, const std::vector<ggml_tensor*>& lv) {
                        return ggml_concat(ctx, lv[0], lv[1], 2);
                    });
                emit("CONCAT", "[37,37,1024]+[37,37,1] dim2", 1, tv, tc);
            }

            printf("    %-16s %-34s %4d %9.3fms %9.3fms %7.3fx %+9.3fms\n",
                   "TOTAL", "(N1+N2+N3, floor-deducted)", 0, tot_v, tot_c,
                   tot_v / tot_c, tot_v - tot_c);
            printf("    NOTE: sections K and L are NOT included here; K is 13.015 vs\n");
            printf("    15.764 ms (vk faster by 2.749 ms) and L is 14.082 vs 13.943 ms.\n");

            // ---- N4: is section M's O(N^2) node count or buffer count? -----
            // M built N INDEPENDENT {8,8,1,1} add nodes, each with its OWN leaf
            // set, i.e. 4*N separate backend buffers (8192 at N=2048). No real
            // graph has that many leaf buffers, so the O(N^2) could be
            // ggml-vulkan's per-BUFFER cost rather than its per-NODE cost. This
            // isolates the two: N independent add nodes over ONE shared leaf
            // (1 buffer) against the same N nodes over N leaf buffers.
            printf("\n[N4] section M reconciliation: node count vs buffer count\n");
            printf("    %-34s %6s %12s %12s %10s\n", "layout", "N",
                   "vk ms", "cu ms", "vk us/node");
            const int Ns[] = {256, 512, 1024, 2048};
            for (int mode = 0; mode < 2; mode++) {
                for (int N : Ns) {
                    auto mk = [&](ggml_backend_t b) {
                        Built r;
                        // mode 1 allocates 1 shared leaf + N private leaves + N
                        // adds = 2N+1 tensors, so the pool has to be sized for
                        // that, not for N.
                        ggml_init_params ip = {
                            ggml_tensor_overhead() * (size_t)(2 * N + 64) +
                                ggml_graph_overhead_custom(N + 16, false),
                            nullptr, true};
                        r.ctx = ggml_init(ip);
                        r.gf = ggml_new_graph_custom(r.ctx, N + 16, false);
                        ggml_tensor* x = ggml_new_tensor_4d(r.ctx, GGML_TYPE_F32, 8, 8, 1, 1);
                        r.leaves.push_back(x);
                        if (mode == 1) {
                            for (int i = 0; i < N; i++) {
                                ggml_tensor* a = ggml_new_tensor_4d(r.ctx, GGML_TYPE_F32, 8, 8, 1, 1);
                                r.leaves.push_back(a);
                                ggml_tensor* y = ggml_add(r.ctx, a, a);
                                ggml_set_output(y);
                                ggml_build_forward_expand(r.gf, y);
                                if (i == 0) r.y = y;
                            }
                        } else {
                            for (int i = 0; i < N; i++) {
                                ggml_tensor* y = ggml_add(r.ctx, x, x);
                                ggml_set_output(y);
                                ggml_build_forward_expand(r.gf, y);
                                if (i == 0) r.y = y;
                            }
                        }
                        for (ggml_tensor* t : r.leaves) {
                            ggml_set_input(t);
                            ggml_backend_buffer_t buf = ggml_backend_alloc_buffer(b, ggml_nbytes(t));
                            ggml_backend_tensor_alloc(buf, t, ggml_backend_buffer_get_base(buf));
                            r.bufs.push_back(buf);
                            fill_det(t);
                        }
                        r.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(b));
                        ggml_gallocr_alloc_graph(r.alloc, r.gf);
                        return r;
                    };
                    Built bv = mk(be);
                    Built bc = mk(bec);
                    double p50;
                    const double tv = run_per_op(be,  bv, 1, 3, 10, &p50);
                    const double tc = run_per_op(bec, bc, 1, 3, 10, &p50);
                    destroy(bv); destroy(bc);
                    printf("    %-34s %6d %11.3fms %11.3fms %10.3f\n",
                           mode == 0 ? "N nodes, 1 shared leaf buffer"
                                     : "N nodes, N leaf buffers", N, tv, tc,
                           tv * 1000.0 / N);
                }
            }
            destroy(flush_vk); destroy(flush_cu);
            ggml_backend_free(bec);
        }
    }

    // ---------------- P: L2 residency of the n_rep microbench ---------------
    // WHY: section N produced per-op Vulkan times that are physically
    // impossible -- ADD {1024,1370}+{1024,1370} at 0.57 us/node is 16.8 MB in
    // 0.57 us = 29.5 TB/s, and the RTX 4090's DRAM peak is 1.008 TB/s. The
    // n_rep=4 working set of that row is 4 x (2 x 5.61 MB src + 5.61 MB dst) =
    // 67 MB, which fits inside the 4090's 72 MB L2, so the 20 repeated
    // iterations re-read the SAME bytes out of L2 and the "bandwidth" is
    // fictional. This section sweeps n_rep on that one shape: if the per-op
    // time is flat until the working set passes L2 and then jumps to the DRAM
    // rate, every n_rep-based number in K/L/N is contaminated and must be
    // re-measured with a working set above L2 (or an L2 flush).
    if (strchr(only, 'P')) {
        ggml_backend_t bec = ggml_backend_cuda_init(0);
        if (!bec) {
            printf("\n[P] CUDA backend unavailable, section skipped\n");
        } else {
            printf("\n[P] L2 residency sweep: ADD {1024,1370}+{1024,1370}, 16.8 MB/op\n");
            printf("    4090 L2 = 72 MB, DRAM peak 1.008 TB/s; 16.8 MB/op x n_rep = working set\n");
            printf("    un-flushed (run_per_op) and L2-flushed (run_flushed) side by side\n");
            printf("    %6s %10s %11s %11s %9s %9s | %11s %11s %9s %9s\n", "n_rep",
                   "ws MB", "vk ms/op", "cu ms/op", "vk GB/s", "cu GB/s",
                   "vk fl ms", "cu fl ms", "vk GB/s", "cu GB/s");
            const double bytes = 3.0 * 1024.0 * 1370.0 * 4.0;
            Built flush_vk = build_flush(be);
            Built flush_cu = build_flush(bec);
            const int reps[] = {1, 2, 4, 8, 16, 32, 64};
            for (int rep : reps) {
                auto mk_leaves = [&](ggml_context* ctx, int) {
                    return std::vector<ggml_tensor*>{
                        ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1024, 1370, 1, 1),
                        ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1024, 1370, 1, 1)};
                };
                auto mk_op = [&](ggml_context* ctx, int,
                                 const std::vector<ggml_tensor*>& lv) {
                    return ggml_add(ctx, lv[0], lv[1]);
                };
                Built bv = build_multi(be,  24, rep, mk_leaves, mk_op, -1);
                Built bc = build_multi(bec, 24, rep, mk_leaves, mk_op, -1);
                double p50;
                const double tv = run_per_op(be,  bv, rep, warmup, iters, &p50);
                const double tc = run_per_op(bec, bc, rep, warmup, iters, &p50);
                const double fv = run_flushed(be,  bv, flush_vk, rep, warmup, iters, &p50);
                const double fc = run_flushed(bec, bc, flush_cu, rep, warmup, iters, &p50);
                destroy(bv); destroy(bc);
                printf("    %6d %10.1f %10.4fms %10.4fms %9.0f %9.0f | %10.4fms %10.4fms %9.0f %9.0f\n",
                       rep, bytes * rep / 1048576.0, tv, tc,
                       bytes / (tv / 1e3) / 1e9, bytes / (tc / 1e3) / 1e9,
                       fv, fc, bytes / (fv / 1e3) / 1e9, bytes / (fc / 1e3) / 1e9);
            }
            destroy(flush_vk); destroy(flush_cu);
            ggml_backend_free(bec);
        }
    }

    // ---------------- Q: why does the CUDA arm of K disagree with nsys? ----
    // WHY: K's CUDA arm measures the 96 `qkv/proj 1024x1024` nodes at 0.063 ms
    // each (un-flushed) / 0.063 ms (flushed), while the nsys kernel profile of
    // the REAL moge3 CUDA run attributes 2982.3 us to 96
    // `ampere_fp16_s1688gemm_fp16_64x64_sliced1x4_ldg8_f2f_tn` launches =
    // 31.07 us each. That is a 2.03x disagreement on the single largest row of
    // the graph, so K's Vulkan/CUDA ratio cannot be quoted until it is
    // explained (method requirement: when the microbench and the end-to-end
    // disagree by more than the A/B noise, suspect the microbench FIRST).
    //
    // The bench arm calls ggml_prec_set_acc(r, GGML_PREC_F32) ON TOP of
    // MAPGGML_F16_GEMM_ACC32=1, while production only sets the env (the
    // builder's vk_f16_acc32() hook is Vulkan-only). This measures all four
    // combinations on the same shape, both cache states, so the 2x has a name.
    if (strchr(only, 'Q')) {
        ggml_backend_t bec = ggml_backend_cuda_init(0);
        if (!bec) {
            printf("\n[Q] CUDA backend unavailable, section skipped\n");
        } else {
            printf("\n[Q] CUDA encoder linear 1024x1024x1370: which arm matches nsys?\n");
            printf("    nsys (real graph, 96 launches of\n"
                   "    ampere_fp16_s1688gemm_fp16_64x64_sliced1x4_ldg8_f2f_tn): 31.07 us\n");
            const int64_t k = 1024, m = 1024, n = 1370;
            const int rep = 8;
            Built flush_cu = build_flush(bec);
            const double floor_cu = measure_floor(bec, warmup, iters);
            printf("    per-graph floor cu %.4f ms (subtracted)\n", floor_cu);
            printf("    %-46s %12s %12s\n", "arm", "unflushed", "flushed");
            struct Arm { const char* tag; ggml_type wt; int prec; };
            const Arm arms[] = {
                {"F16 w + ggml_prec_set_acc(F32)  [K's arm]", GGML_TYPE_F16, 1},
                {"F16 w, env only (production)          ", GGML_TYPE_F16, 0},
                {"F16 w + ggml_prec_set_acc(DEFAULT)    ", GGML_TYPE_F16, 2},
                {"F32 w                                 ", GGML_TYPE_F32, 0},
            };
            for (const auto& a : arms) {
                Built b = build_multi(bec, 24, rep,
                    [&](ggml_context* ctx, int) {
                        return std::vector<ggml_tensor*>{
                            ggml_new_tensor_2d(ctx, a.wt, k, m),
                            ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n)};
                    },
                    [&](ggml_context* ctx, int, const std::vector<ggml_tensor*>& lv) {
                        ggml_tensor* r = ggml_mul_mat(ctx, lv[0], lv[1]);
                        if (a.prec == 1) ggml_prec_set_acc(r, GGML_PREC_F32);
                        if (a.prec == 2) ggml_prec_set_acc(r, GGML_PREC_DEFAULT);
                        return r;
                    }, a.wt == GGML_TYPE_F32 ? 0 : -1);
                double p50;
                const double tu = run_per_op(bec, b, rep, warmup, iters, &p50) -
                                  floor_cu / rep;
                const double tf = run_flushed(bec, b, flush_cu, rep, warmup, iters, &p50) -
                                  floor_cu / rep;
                destroy(b);
                printf("    %-46s %10.4fms %10.4fms\n", a.tag, tu, tf);
            }
            destroy(flush_cu);
            ggml_backend_free(bec);
        }
    }

    ggml_backend_free(be);
    return 0;
}
