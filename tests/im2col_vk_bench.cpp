// moge3/moge2 Vulkan im2col microbench (tests-only, no ggml patch).
//
// WHY: the 2026-12-10 Vulkan per-node profile (GGML_VK_PERF_LOGGER, coopmat2
// off, moge3 f16 518x518 S=1, last of 3 steady-state iterations, 65.14 ms)
// puts IM2COL at 74 nodes / 17208.3 us = 26.4%, the single largest op. CUDA
// patch 0006 took 2.4-2.9x BIT-EXACTLY out of the same op by giving one block
// 4 adjacent iow so the 9x window reuse reaches L1. The question this bench
// answers is whether the Vulkan shader has the same headroom, i.e. whether it
// is reuse-bound (worth a 0008 patch) or already at the store-bandwidth
// ceiling (not worth it).
//
// LAYOUT (iron rule #4): ggml_im2col's dst is {ne0=IC*KH*KW, ne1=OW, ne2=OH,
// ne3=batch} — CHW fastest (ggml.c ggml_im2col: `ne = {a->ne[2]*a->ne[1]*a->ne[0],
// OW, OH, batch}`), and im2col.comp's dst_row is
// `((batch*OH + oh)*OW + ow) * CHW`, which agrees. The kernel `a` is
// {KW, KH, IC, 1} and is only used for its SHAPE by the Vulkan path
// (ggml_vk_im2col reads src0->ne[0]/ne[1] and nothing else).
//
// The four shapes are moge3's real ConvStack shapes, recovered from the
// MUL_MAT rows of the same profile (a 3x3 s1 p1 conv's im2col output IS the
// mul_mat's src0, so m = OW*OH and k = IC*KH*KW):
//   m=350464 n=32  k=576  -> OW=OH=592, IC=64
//   m=87616  n=64  k=576  -> OW=OH=296, IC=64
//   m=21904  n=128 k=1152 -> OW=OH=148, IC=128
//   m=5476   n=256 k=2304 -> OW=OH=74,  IC=256
// moge2 is identical minus the normal head, so the same four shapes cover it.
//
// METRIC: write GB/s = dst_bytes / time. The dst write is the op's only
// mandatory DRAM traffic when the 9x window reuse hits cache; the read side is
// at best src_bytes (one pass over the input) and at worst dst_bytes (every tap
// re-read from DRAM), so the write rate alone is the clean discriminator:
// a reuse-bound kernel writes far below the device's store ceiling, a
// bandwidth-bound one sits near it.
#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-vulkan.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
    const bool f16_dst = argc > 1 && strcmp(argv[1], "f16") == 0;
    const ggml_type dt = f16_dst ? GGML_TYPE_F16 : GGML_TYPE_F32;

    ggml_backend_t be = ggml_backend_vk_init(0);
    if (!be) { fprintf(stderr, "vulkan backend init failed\n"); return 1; }
    printf("backend: %s   dst_type: %s\n", ggml_backend_name(be),
           f16_dst ? "f16" : "f32");

    struct Shape { int OW; int IC; int KW; int KH; int s; int p; const char* tag; };
    const Shape shapes[] = {
        // K=1 calibration FIRST: taps == 1.0x, so read traffic MUST equal
        // dst_bytes and no window reuse is possible. Whatever total-traffic
        // rate this row reaches IS the device's achievable DRAM ceiling for
        // this access pattern, which is what turns the K=3 rows' implied read
        // traffic into a number instead of an assumption.
        {592,  64, 1, 1, 1, 0, "calib K=1 592"},
        {592,  64, 3, 3, 1, 1, "moge lvl0 592"},
        {296,  64, 3, 3, 1, 1, "moge lvl1 296"},
        {148, 128, 3, 3, 1, 1, "moge lvl2 148"},
        { 74, 256, 3, 3, 1, 1, "moge lvl3  74"},
        // NO-REUSE TWINS. IC is scaled up by exactly the tap count (x9 for K=3)
        // with K=1 p=0, so dst_bytes AND CHW (= IC*KH*KW) are byte-for-byte the
        // same as the lvl0/lvl1 rows above, but taps == 1.0x makes window reuse
        // impossible by construction. Equal time => the K=3 row is moving the
        // same DRAM bytes => its 9x window reuse is ZERO. A ratio near
        // (dst+src)/(dst+dst) would instead mean the reuse is already there.
        {592, 576, 1, 1, 1, 0, "twin lvl0 noreuse"},
        {296, 576, 1, 1, 1, 0, "twin lvl1 noreuse"},
        // WIDE-WINDOW TWINS: the decisive read-vs-dispatch discriminator.
        // dst (807 MB) and CHW (576) are held byte-identical to lvl0 while the
        // source shrinks 7x / 60x, because the taps are spread over fewer
        // channel planes (IC=9 / IC=1) in a wider 2D window. A warp's 32
        // consecutive chw_idx then land in ONE plane's contiguous 2D
        // neighbourhood, i.e. this is the "perfect reuse" end of the spectrum.
        //   read-traffic-bound => time falls to ~dst/ceiling = 0.87 ms
        //   dispatch/issue-bound => time stays at lvl0's ~1.585 ms
        {592,   9, 8,  8, 1, 0, "widewin 8x8 IC9"},
        {592,   1, 24, 24, 1, 0, "widewin 24x24 IC1"},
        // wide-row control: a shape whose 9x reuse is trivially cheap
        {  8, 1024, 3, 3, 1, 1, "control 8x1024"},
    };

    const int warmup = 5, iters = 20;
    double ceiling_gbs = 0.0;   // set by the reference block below

    // ---- device achieved-bandwidth reference: an elementwise ADD over the
    // SAME 807 MB a lvl0 im2col writes (reads 2x807, writes 807 = 2421 MB,
    // zero reuse possible). This is the number the im2col rows have to be
    // judged against — NOT the 1008 GB/s spec sheet figure, which no real
    // kernel reaches.
    //
    // ggml_add, not ggml_cpy: the first attempt used cpy(a, b) and reported
    // 51676 GB/s (807 MB in 0.031 ms), i.e. an EMPTY graph — cpy's dst is a
    // view of b, which was never marked as an output, so nothing ran. A
    // physically impossible rate is the tell; the readback below is the guard.
    {
        const size_t n = (size_t)592 * 592 * 576;
        ggml_init_params ip = {ggml_tensor_overhead() * 8 + ggml_graph_overhead(),
                               nullptr, true};
        ggml_context* ctx = ggml_init(ip);
        ggml_tensor* a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        ggml_tensor* b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        ggml_tensor* y = ggml_add(ctx, a, b);
        ggml_set_input(a);
        ggml_set_input(b);
        ggml_set_output(y);
        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_t abuf = ggml_backend_alloc_buffer(be, ggml_nbytes(a));
        ggml_backend_tensor_alloc(abuf, a, ggml_backend_buffer_get_base(abuf));
        ggml_backend_buffer_t bbuf = ggml_backend_alloc_buffer(be, ggml_nbytes(b));
        ggml_backend_tensor_alloc(bbuf, b, ggml_backend_buffer_get_base(bbuf));
        // y must be pre-allocated too, or the readback guard below trips
        // GGML_ASSERT(buf != NULL) — gallocr only assigns y's buffer inside
        // the graph alloc, which has been torn down by the time we read.
        ggml_backend_buffer_t ybuf = ggml_backend_alloc_buffer(be, ggml_nbytes(y));
        ggml_backend_tensor_alloc(ybuf, y, ggml_backend_buffer_get_base(ybuf));
        std::vector<float> ha(n, 1.0f);
        std::vector<float> hb(n, 2.0f);
        ggml_backend_tensor_set(a, ha.data(), 0, ggml_nbytes(a));
        ggml_backend_tensor_set(b, hb.data(), 0, ggml_nbytes(b));
        for (int i = 0; i < warmup; i++) ggml_backend_graph_compute(be, gf);
        std::vector<double> ms;
        for (int i = 0; i < iters; i++) {
            auto t0 = std::chrono::steady_clock::now();
            ggml_backend_graph_compute(be, gf);
            auto t1 = std::chrono::steady_clock::now();
            ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::sort(ms.begin(), ms.end());
        const double mn = ms.front();
        // guard: if the graph did not actually run, y is 0 and the rate is
        // meaningless (this is how the 51676 GB/s bogus row was caught)
        std::vector<float> tail(4, -1.0f);
        ggml_backend_tensor_get(y, tail.data(), (n - 4) * sizeof(float),
                                4 * sizeof(float));
        const bool ran = tail[0] == 3.0f && tail[3] == 3.0f;
        const double bytes = 3.0 * (double)n * sizeof(float);
        ceiling_gbs = bytes / (mn / 1e3) / 1e9;
        printf("%-16s elementwise add, 2x%.0f MB in + %.0f MB out  min %8.3f ms"
               "  => %7.1f GB/s achieved   [%s]\n",
               "DEVICE CEILING", (double)n * 4 / 1e6, (double)n * 4 / 1e6, mn,
               ceiling_gbs,
               ran ? "readback 3.0 == 1.0+2.0 OK" : "!!! GRAPH DID NOT RUN");
        ggml_backend_buffer_free(abuf);
        ggml_backend_buffer_free(bbuf);
        ggml_backend_buffer_free(ybuf);
        ggml_free(ctx);
    }

    for (const auto& s : shapes) {
        const int OH = s.OW;
        const int IW = (s.OW - 1) * s.s + s.KW - 2 * s.p;
        const int IH = (s.OW - 1) * s.s + s.KH - 2 * s.p;
        const size_t n_src = (size_t)IW * IH * s.IC;
        const size_t n_dst = (size_t)s.OW * OH * s.IC * s.KH * s.KW;

        ggml_init_params ip = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(),
                               nullptr, true};
        ggml_context* ctx = ggml_init(ip);
        ggml_tensor* a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.KW, s.KH, s.IC, 1);
        ggml_tensor* b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, IW, IH, s.IC, 1);
        ggml_tensor* y = ggml_im2col(ctx, a, b, s.s, s.s, s.p, s.p, 1, 1, true, dt);
        ggml_set_input(a);
        ggml_set_input(b);
        ggml_set_output(y);
        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);

        // leaf inputs in DEDICATED external buffers: gallocr reuses
        // INPUT-flagged leaf buffers after their last in-graph consumer
        // (pitfall #16), and this bench computes the SAME graph N times.
        ggml_backend_buffer_t abuf = ggml_backend_alloc_buffer(be, ggml_nbytes(a));
        ggml_backend_tensor_alloc(abuf, a, ggml_backend_buffer_get_base(abuf));
        ggml_backend_buffer_t bbuf = ggml_backend_alloc_buffer(be, ggml_nbytes(b));
        ggml_backend_tensor_alloc(bbuf, b, ggml_backend_buffer_get_base(bbuf));
        ggml_backend_buffer_t ybuf = ggml_backend_alloc_buffer(be, ggml_nbytes(y));
        ggml_backend_tensor_alloc(ybuf, y, ggml_backend_buffer_get_base(ybuf));

        std::vector<float> ha(ggml_nelements(a), 0.0f);
        std::vector<float> hb(n_src);
        for (size_t i = 0; i < n_src; i++) {
            hb[i] = (float)((i * 2654435761u) % 1000) / 500.0f - 1.0f;
        }
        ggml_backend_tensor_set(a, ha.data(), 0, ggml_nbytes(a));
        ggml_backend_tensor_set(b, hb.data(), 0, ggml_nbytes(b));

        auto run = [&] { ggml_backend_graph_compute(be, gf); };
        for (int i = 0; i < warmup; i++) run();
        std::vector<double> ms;
        for (int i = 0; i < iters; i++) {
            auto t0 = std::chrono::steady_clock::now();
            run();
            auto t1 = std::chrono::steady_clock::now();
            ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::sort(ms.begin(), ms.end());
        const double mn  = ms.front();
        const double p50 = ms[ms.size() / 2];

        const double dst_bytes = (double)n_dst * ggml_type_size(dt);
        const double src_bytes = (double)n_src * sizeof(float);
        const double w_gbs = dst_bytes / (mn / 1e3) / 1e9;
        // total DRAM traffic under the two extremes, as a RATE: the reuse-free
        // rate is the one that should sit on the device ceiling if the kernel
        // is bandwidth-bound (a dispatch/issue-bound kernel would not track it
        // across a 16x size sweep).
        const double tot_lo = (dst_bytes + src_bytes) / (mn / 1e3) / 1e9;
        const double tot_hi = (dst_bytes + (double)n_dst * sizeof(float)) / (mn / 1e3) / 1e9;
        // THE decision number: how much faster this row could possibly be if
        // the read side were perfect (one pass over src, nothing re-read). It
        // is measured against the ACHIEVED ceiling, not the spec sheet, and it
        // is a hard upper bound on what any 0008 reuse patch can win.
        const double ideal_ms = (dst_bytes + src_bytes) / (ceiling_gbs * 1e9) * 1e3;
        const double headroom = ideal_ms > 0.0 ? mn / ideal_ms : 0.0;

        printf("%-16s OW=%3d IC=%4d K=%2dx%-2d min %8.3f ms  write %7.1f GB/s"
               "  tot %7.1f..%7.1f GB/s  HEADROOM %5.2fx"
               "  (dst %.0f MB, src %.0f MB, taps %.1fx)\n",
               s.tag, s.OW, s.IC, s.KW, s.KH, mn, w_gbs, tot_lo, tot_hi,
               headroom, dst_bytes / 1e6, src_bytes / 1e6,
               (double)n_dst / (double)n_src);

        if (const char* dp = getenv("MAPGGML_IM2COL_DUMP")) {
            std::vector<char> out(ggml_nbytes(y));
            ggml_backend_tensor_get(y, out.data(), 0, out.size());
            char path[512];
            snprintf(path, sizeof(path), "%s_%s_ow%d_ic%d.bin", dp,
                     f16_dst ? "f16" : "f32", s.OW, s.IC);
            FILE* f = fopen(path, "wb");
            if (f) { fwrite(out.data(), 1, out.size(), f); fclose(f); }
        }

        ggml_backend_buffer_free(abuf);
        ggml_backend_buffer_free(bbuf);
        ggml_backend_buffer_free(ybuf);
        ggml_free(ctx);
    }
    ggml_backend_free(be);
    return 0;
}
