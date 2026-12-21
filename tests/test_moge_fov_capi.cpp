// C-API test for the MoGe optional known-FoV input (fov_x_deg).
//
//   test_moge_fov_capi <moge2|moge3>.gguf
//
// Verifies: mapggml_run_frames_priors accepts mapggml_prior_inputs.fov_x_deg
// on MoGe-2/MoGe-3, fixes the normalized focal exactly like the official
// infer(fov_x=...) formula (fx = 0.5 / tan(deg2rad(fov_x) / 2), fy = fx * ar),
// rejects out-of-range fov_x, rejects fov_x combined with pointer priors and
// pointer priors alone, and keeps the no-prior call equivalent to the v1
// entry point (bit-identical).
#include "mapggml/capi.h"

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
    const float fov = 60.0f;
    mapggml_prior_inputs pi;
    std::memset(&pi, 0, sizeof(pi));
    pi.fov_x_deg = fov;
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
