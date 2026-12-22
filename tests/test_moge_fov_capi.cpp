// C-API tests for the MoGe-2/MoGe-3 official infer() surface.
//
//   test_moge_fov_capi <moge2|moge3>.gguf
//
// Verifies: fov_x_deg (fixed focal + exact formula, range/prior validation,
// NULL-prior v1 equivalence), default apply_mask=True (+inf outside mask,
// normal zeroed) and apply_mask=0 finite/unmasked contract, force_projection,
// use_fp16 0/1 and invalid-option rejection, per-call refine_steps /
// return_per_step (moge2 rejects refine_steps>0), monocular batch S=2,
// same-ctx consecutive-inference condition-cache invalidation, and the
// official raw-image protocol (round() encoder grid via in-graph antialias,
// original-size output, resolution_level/num_tokens).
#include "mapggml/capi.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const char* name, const std::string& detail = "") {
    std::printf("[%s] %s%s%s\n", ok ? "PASS" : "FAIL", name,
                ok ? "" : " — ", detail.c_str());
    if (!ok) g_failures++;
}

float lcg_f32(unsigned int& state) {
    state = state * 1664525u + 1013904223u;
    return (float)((state >> 8) & 0xFF) / 255.0f;
}

double expected_fx(double fov_deg) {
    const double pi = 3.14159265358979323846;
    return 0.5 / std::tan(fov_deg * pi / 180.0 / 2.0);
}

}  // namespace

int main(int argc, char** argv) {
    const char* model_path = argc > 1 ? argv[1] : "";
    if (!*model_path) {
        std::printf("SKIP: no GGUF model\nusage: test_moge_fov_capi "
                    "<moge2|moge3>.gguf\n");
        return 77;
    }
    check(mapggml_abi_version() == MAPGGML_CAPI_ABI_VERSION, "abi_version");

    mapggml_options* opts = mapggml_options_new();
    mapggml_options_set_device(opts, "auto");
    void* ctx = mapggml_load(model_path, opts);
    mapggml_options_free(opts);
    if (!ctx) {
        check(false, "load", mapggml_last_error());
        return 1;
    }
    check(true, "load");

    const int S = 1;  // MoGe is monocular
    int ISZ = mapggml_default_image_size(ctx);
    if (ISZ <= 0) ISZ = 518;
    const int H = ISZ, W = ISZ;
    const double ar = (double)W / (double)H;
    std::vector<float> frames((size_t)3 * H * W);
    {
        unsigned int st = 11u;
        for (float& v : frames) v = lcg_f32(st);
    }

    mapggml_result r_auto, r_null, r_fov, r_fov2, r_bad, r_mix, r_ptr;
    std::memset(&r_auto, 0, sizeof(r_auto));
    std::memset(&r_null, 0, sizeof(r_null));
    std::memset(&r_fov, 0, sizeof(r_fov));
    std::memset(&r_fov2, 0, sizeof(r_fov2));
    std::memset(&r_bad, 0, sizeof(r_bad));
    std::memset(&r_mix, 0, sizeof(r_mix));
    std::memset(&r_ptr, 0, sizeof(r_ptr));

    int rc = mapggml_run_frames(ctx, frames.data(), S, H, W, &r_auto);
    check(rc == 0, "run_frames (focal estimated)", rc ? mapggml_last_error() : "");
    const std::string arch = r_auto.architecture ? r_auto.architecture : "";
    check(arch == "moge2" || arch == "moge3", "MoGe architecture", arch);
    check(r_auto.intrinsics != nullptr, "auto intrinsics present");
    // Official infer() default apply_mask=True: points/depth are +inf outside
    // the binary mask and finite inside; mask is 0/1.
    if (rc == 0 && r_auto.depth && r_auto.mask && r_auto.local_points) {
        bool mask_ok = true, inf_ok = true;
        size_t nmask = 0;
        for (size_t i = 0; i < (size_t)H * W; i++) {
            const float mv = r_auto.mask[i];
            if (mv != 0.0f && mv != 1.0f) mask_ok = false;
            if (mv > 0.5f) {
                nmask++;
                if (!std::isfinite(r_auto.depth[i]) ||
                    !std::isfinite(r_auto.local_points[3 * i]) ||
                    !std::isfinite(r_auto.local_points[3 * i + 2]))
                    inf_ok = false;
            } else {
                if (!std::isinf(r_auto.depth[i]) ||
                    !std::isinf(r_auto.local_points[3 * i]) ||
                    !std::isinf(r_auto.local_points[3 * i + 2]))
                    inf_ok = false;
            }
        }
        check(mask_ok, "mask is binary 0/1");
        check(inf_ok, "default apply_mask: +inf outside mask, finite inside");
        check(nmask > 0 || std::isinf(r_auto.depth[0]), "mask populated");
    }
    // MoGe-3 carries the normal head -> C ABI must expose it; MoGe-2 does not.
    if (arch == "moge3") {
        check(r_auto.normal != nullptr, "moge3 C ABI normal present");
        if (r_auto.normal) {
            bool norm_ok = true;
            size_t valid_n = 0;
            for (size_t i = 0; i < (size_t)H * W; i++) {
                const float nx = r_auto.normal[3 * i + 0];
                const float ny = r_auto.normal[3 * i + 1];
                const float nz = r_auto.normal[3 * i + 2];
                if (!std::isfinite(nx) || !std::isfinite(ny) ||
                    !std::isfinite(nz)) norm_ok = false;
                const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
                const bool mk = r_auto.mask && r_auto.mask[i] > 0.5f;
                if (mk) {
                    valid_n++;
                    if (std::fabs(len - 1.0f) > 2e-3f) norm_ok = false;
                } else if (len > 1e-6f) {
                    norm_ok = false;
                }
            }
            check(norm_ok, "moge3 normal unit on mask / zero outside");
            check(valid_n > 0, "moge3 normal non-empty on mask");
        }
    } else {
        check(r_auto.normal == nullptr, "moge2 has no normal output");
    }

    // priors == NULL must stay bit-identical to the v1 entry point
    rc = mapggml_run_frames_priors(ctx, frames.data(), S, H, W, nullptr, &r_null);
    check(rc == 0, "run_frames_priors(NULL)",
          rc ? mapggml_last_error() : "");
    if (rc == 0 && r_auto.depth && r_null.depth && r_auto.intrinsics &&
        r_null.intrinsics) {
        const size_t n = (size_t)H * W;
        check(std::memcmp(r_auto.depth, r_null.depth, n * sizeof(float)) == 0 &&
                  std::memcmp(r_auto.intrinsics, r_null.intrinsics,
                              9 * sizeof(float)) == 0,
              "NULL priors == v1 entry point");
    }

    // fov_x_deg override: fixed normalized focal matches official infer()
    // (use the official eval contract apply_mask=False for finite maps)
    mapggml_moge_infer_options mo_unmasked;
    std::memset(&mo_unmasked, 0, sizeof(mo_unmasked));
    mo_unmasked.force_projection = -1;
    mo_unmasked.apply_mask = 0;
    mo_unmasked.refine_steps = -1;
    mo_unmasked.use_fp16 = -1;
    mo_unmasked.return_per_step = -1;
    const float fov = 60.0f;
    mapggml_prior_inputs pi;
    std::memset(&pi, 0, sizeof(pi));
    pi.fov_x_deg = fov;
    pi.moge = &mo_unmasked;
    rc = mapggml_run_frames_priors(ctx, frames.data(), S, H, W, &pi, &r_fov);
    check(rc == 0, "fov_x_deg accepted", rc ? mapggml_last_error() : "");
    if (rc == 0 && r_fov.intrinsics) {
        const double fx = expected_fx(fov);
        const double fy = fx * ar;
        check(std::fabs((double)r_fov.intrinsics[0] - fx) < 2e-5,
              "intrinsics fx == 0.5/tan(fov_x/2)",
              std::to_string(r_fov.intrinsics[0]) + " vs " +
                  std::to_string(fx));
        check(std::fabs((double)r_fov.intrinsics[4] - fy) < 2e-5,
              "intrinsics fy == fx * aspect",
              std::to_string(r_fov.intrinsics[4]) + " vs " +
                  std::to_string(fy));
        bool finite = true;
        for (size_t i = 0; i < (size_t)H * W; i++)
            if (!std::isfinite(r_fov.depth[i])) finite = false;
        check(finite, "fov_x outputs finite");
    }
    // a second angle must move the intrinsics to its own formula
    mapggml_prior_inputs pi2;
    std::memset(&pi2, 0, sizeof(pi2));
    pi2.fov_x_deg = 90.0f;
    pi2.moge = &mo_unmasked;
    rc = mapggml_run_frames_priors(ctx, frames.data(), S, H, W, &pi2, &r_fov2);
    check(rc == 0, "second fov_x_deg accepted",
          rc ? mapggml_last_error() : "");
    if (rc == 0 && r_fov2.intrinsics)
        check(std::fabs((double)r_fov2.intrinsics[0] - expected_fx(90.0)) <
                  2e-5,
              "fov_x 90 -> fx 0.5",
              std::to_string(r_fov2.intrinsics[0]));

    // invalid angles are rejected
    mapggml_prior_inputs bad;
    std::memset(&bad, 0, sizeof(bad));
    bad.fov_x_deg = 200.0f;
    rc = mapggml_run_frames_priors(ctx, frames.data(), S, H, W, &bad, &r_bad);
    check(rc != 0 && mapggml_last_error()[0] != '\0',
          "out-of-range fov_x rejected", mapggml_last_error());

    // fov_x cannot be mixed with pointer priors; pointer priors alone are
    // unsupported on MoGe
    std::vector<float> depth((size_t)H * W, 1.0f);
    mapggml_prior_inputs mix = pi;
    mix.depth = depth.data();
    rc = mapggml_run_frames_priors(ctx, frames.data(), S, H, W, &mix, &r_mix);
    check(rc != 0, "fov_x + pointer priors rejected", mapggml_last_error());
    mapggml_prior_inputs ptr;
    std::memset(&ptr, 0, sizeof(ptr));
    ptr.depth = depth.data();
    rc = mapggml_run_frames_priors(ctx, frames.data(), S, H, W, &ptr, &r_ptr);
    check(rc != 0, "pointer priors rejected on MoGe", mapggml_last_error());

    // MoGe-3 optional per-step outputs (official infer(return_per_step=True))
    // via mapggml_options_set_return_per_step: initial + refine_steps entries,
    // and the last entry must be bit-identical to the final outputs.
    if (arch == "moge3") {
        mapggml_options* o2 = mapggml_options_new();
        mapggml_options_set_device(o2, "auto");
        mapggml_options_set_return_per_step(o2, 1);
        void* ctx2 = mapggml_load(model_path, o2);
        mapggml_options_free(o2);
        mapggml_result rs;
        std::memset(&rs, 0, sizeof(rs));
        if (ctx2) {
            rc = mapggml_run_frames(ctx2, frames.data(), S, H, W, &rs);
            check(rc == 0, "return_per_step run", rc ? mapggml_last_error() : "");
            if (rc == 0) {
                const int st = rs.point_steps;
                const size_t np = (size_t)S * H * W;
                check(st >= 2, "return_per_step point_steps >= 2",
                      "got " + std::to_string(st));
                check(rs.points_per_step && rs.depth_per_step &&
                          rs.intrinsics_per_step,
                      "return_per_step buffers present");
                if (st >= 1 && rs.points_per_step && rs.depth_per_step &&
                    rs.intrinsics_per_step && rs.local_points && rs.depth &&
                    rs.intrinsics) {
                    const size_t last = (size_t)(st - 1);
                    check(std::memcmp(rs.points_per_step + last * np * 3,
                                      rs.local_points,
                                      np * 3 * sizeof(float)) == 0 &&
                              std::memcmp(rs.depth_per_step + last * np,
                                          rs.depth,
                                          np * sizeof(float)) == 0 &&
                              std::memcmp(rs.intrinsics_per_step + last * 9 * S,
                                          rs.intrinsics,
                                          9 * S * sizeof(float)) == 0,
                          "return_per_step last == final");
                    bool finite = true;
                    for (size_t i = 0; i < (size_t)st * np; i++)
                        if (!std::isfinite(rs.depth_per_step[i]))
                            finite = false;
                    check(finite, "return_per_step depths finite");
                }
            }
            mapggml_result_free(&rs);
            mapggml_ctx_free(ctx2);
        } else {
            check(false, "return_per_step context load", mapggml_last_error());
        }
    }

    // ---- official infer() switches via mapggml_moge_infer_options ----
    mapggml_prior_inputs p_unmasked;
    std::memset(&p_unmasked, 0, sizeof(p_unmasked));
    p_unmasked.moge = &mo_unmasked;
    mapggml_result r_unm;
    std::memset(&r_unm, 0, sizeof(r_unm));
    rc = mapggml_run_frames_priors(ctx, frames.data(), S, H, W, &p_unmasked,
                                   &r_unm);
    check(rc == 0, "apply_mask=0 accepted", rc ? mapggml_last_error() : "");
    if (rc == 0 && r_unm.depth && r_unm.local_points) {
        bool finite = true;
        for (size_t i = 0; i < (size_t)H * W; i++)
            if (!std::isfinite(r_unm.depth[i]) ||
                !std::isfinite(r_unm.local_points[3 * i]))
                finite = false;
        check(finite, "apply_mask=0 outputs finite");
        if (arch == "moge3" && r_unm.normal && r_auto.normal) {
            size_t invalid = 0, outside_nonzero = 0;
            for (size_t i = 0; i < (size_t)H * W; i++) {
                if (r_auto.mask[i] > 0.5f) continue;
                invalid++;
                if (r_unm.normal[3 * i] != 0.0f ||
                    r_unm.normal[3 * i + 1] != 0.0f)
                    outside_nonzero++;
            }
            check(invalid == 0 || outside_nonzero > 0,
                  "apply_mask=0 normal unmasked outside mask (official)");
        }
    }

    // force_projection=False: depth unchanged, affine point map differs
    mapggml_moge_infer_options mo_fp0 = mo_unmasked;
    mo_fp0.force_projection = 0;
    mapggml_prior_inputs p_fp0 = pi;
    p_fp0.moge = &mo_fp0;
    mapggml_result r_fp0;
    std::memset(&r_fp0, 0, sizeof(r_fp0));
    rc = mapggml_run_frames_priors(ctx, frames.data(), S, H, W, &p_fp0,
                                   &r_fp0);
    check(rc == 0, "force_projection=0 accepted", rc ? mapggml_last_error() : "");
    if (rc == 0 && r_fp0.depth && r_fp0.local_points && r_fov.depth &&
        r_fov.local_points) {
        check(std::memcmp(r_fp0.depth, r_fov.depth,
                          (size_t)H * W * sizeof(float)) == 0,
              "force_projection=0 keeps depth");
        check(std::memcmp(r_fp0.local_points, r_fov.local_points,
                          (size_t)H * W * 3 * sizeof(float)) != 0,
              "force_projection=0 changes points");
    }

    // use_fp16=0 (F32 compute path) accepted
    mapggml_moge_infer_options mo_f32 = mo_unmasked;
    mo_f32.use_fp16 = 0;
    mapggml_prior_inputs p_f32;
    std::memset(&p_f32, 0, sizeof(p_f32));
    p_f32.moge = &mo_f32;
    mapggml_result r_f32;
    std::memset(&r_f32, 0, sizeof(r_f32));
    rc = mapggml_run_frames_priors(ctx, frames.data(), S, H, W, &p_f32,
                                   &r_f32);
    check(rc == 0, "use_fp16=0 accepted", rc ? mapggml_last_error() : "");
    if (rc == 0 && r_f32.depth) {
        bool finite = true;
        for (size_t i = 0; i < (size_t)H * W; i++)
            if (!std::isfinite(r_f32.depth[i])) finite = false;
        check(finite, "use_fp16=0 finite");
    }

    // use_fp16=1 (F16 autocast-like compute path; CPU stays F32) accepted
    mapggml_moge_infer_options mo_f16 = mo_unmasked;
    mo_f16.use_fp16 = 1;
    mapggml_prior_inputs p_f16;
    std::memset(&p_f16, 0, sizeof(p_f16));
    p_f16.moge = &mo_f16;
    mapggml_result r_f16;
    std::memset(&r_f16, 0, sizeof(r_f16));
    rc = mapggml_run_frames_priors(ctx, frames.data(), S, H, W, &p_f16,
                                   &r_f16);
    check(rc == 0, "use_fp16=1 accepted", rc ? mapggml_last_error() : "");
    if (rc == 0 && r_f16.depth && r_f16.local_points) {
        bool finite = true;
        for (size_t i = 0; i < (size_t)H * W; i++)
            if (!std::isfinite(r_f16.depth[i]) ||
                !std::isfinite(r_f16.local_points[3 * i]))
                finite = false;
        check(finite, "use_fp16=1 finite");
    }
    mapggml_result_free(&r_f16);

    // invalid MoGe option value rejected
    mapggml_moge_infer_options mo_badopt = mo_unmasked;
    mo_badopt.use_fp16 = 2;
    mapggml_prior_inputs p_badopt;
    std::memset(&p_badopt, 0, sizeof(p_badopt));
    p_badopt.moge = &mo_badopt;
    mapggml_result r_badopt;
    std::memset(&r_badopt, 0, sizeof(r_badopt));
    rc = mapggml_run_frames_priors(ctx, frames.data(), S, H, W, &p_badopt,
                                   &r_badopt);
    check(rc != 0, "invalid use_fp16 rejected", mapggml_last_error());
    mapggml_result_free(&r_badopt);

    // runtime refine_steps / return_per_step override (per-call)
    if (arch == "moge3") {
        mapggml_moge_infer_options mo_s0 = mo_unmasked;
        mo_s0.refine_steps = 0;
        mo_s0.return_per_step = 1;
        mapggml_prior_inputs p_s0;
        std::memset(&p_s0, 0, sizeof(p_s0));
        p_s0.moge = &mo_s0;
        mapggml_result r_s0;
        std::memset(&r_s0, 0, sizeof(r_s0));
        rc = mapggml_run_frames_priors(ctx, frames.data(), S, H, W, &p_s0,
                                       &r_s0);
        check(rc == 0, "refine_steps=0 override", rc ? mapggml_last_error() : "");
        if (rc == 0) {
            check(r_s0.point_steps == 1, "refine_steps=0 -> point_steps 1",
                  "got " + std::to_string(r_s0.point_steps));
            check(r_s0.points_per_step != nullptr,
                  "refine_steps=0 per-step buffer");
        }
        mapggml_result_free(&r_s0);
        mapggml_moge_infer_options mo_s1 = mo_unmasked;
        mo_s1.refine_steps = 1;
        mo_s1.return_per_step = 1;
        mapggml_prior_inputs p_s1;
        std::memset(&p_s1, 0, sizeof(p_s1));
        p_s1.moge = &mo_s1;
        mapggml_result r_s1;
        std::memset(&r_s1, 0, sizeof(r_s1));
        rc = mapggml_run_frames_priors(ctx, frames.data(), S, H, W, &p_s1,
                                       &r_s1);
        check(rc == 0, "refine_steps=1 override", rc ? mapggml_last_error() : "");
        if (rc == 0 && r_s1.point_steps == 2 && r_s1.points_per_step) {
            const size_t np = (size_t)S * H * W;
            check(std::memcmp(r_s1.points_per_step + np * 3,
                              r_s1.local_points,
                              np * 3 * sizeof(float)) == 0,
                  "refine_steps=1 last per-step == final");
            check(std::memcmp(r_s1.points_per_step, r_s1.local_points,
                              np * 3 * sizeof(float)) != 0,
                  "refine_steps=1 steps differ");
        }
        mapggml_result_free(&r_s1);
    } else {
        mapggml_moge_infer_options mo_ref = mo_unmasked;
        mo_ref.refine_steps = 1;
        mapggml_prior_inputs p_ref;
        std::memset(&p_ref, 0, sizeof(p_ref));
        p_ref.moge = &mo_ref;
        mapggml_result r_ref;
        std::memset(&r_ref, 0, sizeof(r_ref));
        rc = mapggml_run_frames_priors(ctx, frames.data(), S, H, W, &p_ref,
                                       &r_ref);
        check(rc != 0, "moge2 refine_steps>0 rejected", mapggml_last_error());
        mapggml_result_free(&r_ref);
    }

    // monocular batch S=2 through the C ABI
    {
        std::vector<float> f2((size_t)2 * 3 * H * W);
        std::copy(frames.begin(), frames.end(), f2.begin());
        for (int c = 0; c < 3; c++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    f2[(size_t)(3 + c) * H * W + (size_t)y * W + x] =
                        frames[(size_t)c * H * W + (size_t)y * W + (W - 1 - x)];
        mapggml_result rb;
        std::memset(&rb, 0, sizeof(rb));
        rc = mapggml_run_frames_priors(ctx, f2.data(), 2, H, W, &p_unmasked,
                                       &rb);
        check(rc == 0, "batch S=2 run", rc ? mapggml_last_error() : "");
        if (rc == 0) {
            check(rb.n_views == 2 && rb.height == H && rb.width == W,
                  "batch S=2 geometry");
            check(rb.depth && rb.local_points && rb.mask &&
                      rb.intrinsics && rb.scale,
                  "batch S=2 buffers present");
            if (rb.depth && rb.local_points && rb.intrinsics) {
                bool finite = true;
                for (size_t i = 0; i < (size_t)2 * H * W; i++)
                    if (!std::isfinite(rb.depth[i]) ||
                        !std::isfinite(rb.local_points[3 * i]))
                        finite = false;
                check(finite, "batch S=2 finite");
                check(std::memcmp(rb.depth, rb.depth + (size_t)H * W,
                                  (size_t)H * W * sizeof(float)) != 0,
                      "batch S=2 views independent");
                check(std::isfinite(rb.intrinsics[9]) && rb.intrinsics[9] > 0,
                      "batch S=2 per-view intrinsics present");
            }
        }
        mapggml_result_free(&rb);
    }

    // official infer() image protocol (raw image -> round() encoder grid via
    // in-graph bilinear antialias -> output at original size)
    {
        mapggml_options* o3 = mapggml_options_new();
        mapggml_options_set_device(o3, "auto");
        mapggml_options_set_num_tokens(o3, 1200);
        void* ctx3 = mapggml_load(model_path, o3);
        mapggml_options_free(o3);
        if (!ctx3) {
            check(false, "images ctx load", mapggml_last_error());
        } else {
            const int iw = 96, ih = 64;
            std::vector<uint8_t> rgb((size_t)iw * ih * 3);
            unsigned int st = 77u;
            for (size_t i = 0; i < rgb.size(); i++) rgb[i] = (uint8_t)(lcg_f32(st) * 255.0f);
            mapggml_image_view v;
            v.data = rgb.data();
            v.width = iw;
            v.height = ih;
            v.row_stride_bytes = (size_t)iw * 3;
            v.format = MAPGGML_IMAGE_RGB8;
            mapggml_result ri;
            std::memset(&ri, 0, sizeof(ri));
            rc = mapggml_run_images(ctx3, &v, 1, &ri);
            check(rc == 0, "official images infer accepted",
                  rc ? mapggml_last_error() : "");
            if (rc == 0) {
                check(ri.n_views == 1 && ri.height == ih && ri.width == iw,
                      "images result at original size",
                      std::to_string(ri.width) + "x" +
                          std::to_string(ri.height));
                check(ri.depth && ri.local_points && ri.mask &&
                          ri.intrinsics && ri.scale,
                      "images result buffers present");
                bool finite = true;
                size_t nm = 0;
                for (size_t i = 0; i < (size_t)iw * ih; i++) {
                    if (ri.mask && ri.mask[i] > 0.5f) nm++;
                    if (ri.depth && std::isinf(ri.depth[i])) continue;
                    if (ri.depth && !std::isfinite(ri.depth[i])) finite = false;
                }
                check(finite, "images result depth finite or +inf mask");
                check(nm > 0, "images result has valid mask pixels");
            }
            mapggml_result_free(&ri);
            mapggml_ctx_free(ctx3);
        }
    }

    // Same-ctx consecutive S=1 different inputs: MoGe-3 graph B is reused when
    // its capacities suffice, so the encoder-condition upload cache must be
    // invalidated per inference (otherwise the 2nd run uses run 1's feature).
    {
        std::vector<float> fB = frames;
        for (float& v : fB) v = 1.0f - v;
        mapggml_moge_infer_options mo_rep = mo_unmasked;
        mo_rep.refine_steps = arch == "moge3" ? 1 : -1;
        mapggml_prior_inputs p_rep;
        std::memset(&p_rep, 0, sizeof(p_rep));
        p_rep.moge = &mo_rep;
        mapggml_result rA, rB0, rB1, rA2;
        std::memset(&rA, 0, sizeof(rA));
        std::memset(&rB0, 0, sizeof(rB0));
        std::memset(&rB1, 0, sizeof(rB1));
        std::memset(&rA2, 0, sizeof(rA2));
        int rca = mapggml_run_frames_priors(ctx, frames.data(), S, H, W,
                                            &p_rep, &rA);
        int rcb = mapggml_run_frames_priors(ctx, fB.data(), S, H, W, &p_rep,
                                            &rB0);
        mapggml_options* orep = mapggml_options_new();
        mapggml_options_set_device(orep, "auto");
        void* ctx2 = mapggml_load(model_path, orep);
        mapggml_options_free(orep);
        int rca2 = -1, rcc = -1;
        if (ctx2) {
            // Same A -> B history on the fresh context: identical graph-B
            // capacity and kernel tiling, so only the per-inference cache
            // invalidation is under test.
            rca2 = mapggml_run_frames_priors(ctx2, frames.data(), S, H, W,
                                             &p_rep, &rA2);
            rcc = mapggml_run_frames_priors(ctx2, fB.data(), S, H, W,
                                            &p_rep, &rB1);
        }
        check(rca == 0 && rcb == 0 && rca2 == 0 && rcc == 0,
              "same-ctx repeated inference accepted",
              rca ? mapggml_last_error() : rcb ? mapggml_last_error()
              : rca2 ? mapggml_last_error()
                     : mapggml_last_error());
        if (rca == 0 && rcb == 0 && rcc == 0 && rA.local_points &&
            rB0.local_points && rB1.local_points && rA.depth && rB0.depth &&
            rB1.depth) {
            const size_t np = (size_t)H * W * 3;
            const size_t nd = (size_t)H * W;
            double d_ab = 0.0, d_bf = 0.0;
            for (size_t i = 0; i < np; i++) {
                d_ab = std::max(d_ab,
                                (double)std::fabs(rA.local_points[i] -
                                                  rB0.local_points[i]));
                d_bf = std::max(d_bf,
                                (double)std::fabs(rB0.local_points[i] -
                                                  rB1.local_points[i]));
            }
            for (size_t i = 0; i < nd; i++) {
                d_ab = std::max(d_ab,
                                (double)std::fabs(rA.depth[i] - rB0.depth[i]));
                d_bf = std::max(d_bf,
                                (double)std::fabs(rB0.depth[i] - rB1.depth[i]));
            }
            check(d_ab > 1e-4, "same-ctx inputs produce distinct outputs",
                  std::to_string(d_ab));
            check(d_bf <= 1e-5,
                  "same-ctx 2nd output == fresh-ctx output",
                  std::to_string(d_bf));
        }
        mapggml_result_free(&rA);
        mapggml_result_free(&rB0);
        mapggml_result_free(&rB1);
        mapggml_result_free(&rA2);
        if (ctx2) mapggml_ctx_free(ctx2);
    }

    mapggml_result_free(&r_f32);
    mapggml_result_free(&r_fp0);
    mapggml_result_free(&r_unm);
    mapggml_result_free(&r_ptr);
    mapggml_result_free(&r_mix);
    mapggml_result_free(&r_bad);
    mapggml_result_free(&r_fov2);
    mapggml_result_free(&r_fov);
    mapggml_result_free(&r_null);
    mapggml_result_free(&r_auto);
    mapggml_ctx_free(ctx);

    if (g_failures) {
        std::printf("%d FAILURE(S)\n", g_failures);
        return 1;
    }
    std::printf("ALL MOGE FOV C-API TESTS PASSED\n");
    return 0;
}
