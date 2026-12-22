// mapggml C ABI implementation. See include/mapggml/capi.h for the contract.
// Thin, exception-free translation layer over the C++ core (gguf_loader +
// VGGTRuntime + image_io); all host-facing buffers are malloc'd so the
// caller releases them with mapggml_result_free / mapggml_free_buffer.
#include "mapggml/capi.h"

#include "backend.hpp"
#include "common.hpp"
#include "graph_builder.hpp"
#include "gguf_loader.hpp"
#include "image_io.hpp"
#include "vggt_graph.hpp"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace mapggml;

namespace {

thread_local std::string t_last_error;

void set_last_error(const char* msg) { t_last_error = msg ? msg : ""; }

double steady_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// C++-side snapshot of the opaque options handle.
struct Options {
    std::string device = "auto";
    int threads = 0;
    int image_size = 0;  // 0 = checkpoint's nominal resolution
    std::string resize_mode = "balanced";
    int f32_accuracy = 1;  // GPU f32-accuracy profile (vulkan + cuda)
    int return_per_step = 0;  // MoGe-3 official infer(return_per_step=True)
    int resolution_level = 9;  // MoGe official infer(resolution_level=...)
    int num_tokens = 0;        // MoGe official infer(num_tokens=...) (0 auto)
};

// Session: one GGUF checkpoint + a lazily (re)built runtime for the current
// (S, H, W). A resolution change rebuilds the runtime (weights re-stage) —
// callers that sweep resolutions should expect that cost; keeping the input
// size across calls reuses everything.
struct Ctx {
    std::unique_ptr<GGUFModel> model;
    Backend backend;
    std::unique_ptr<VGGTRuntime> runtime;
    int cur_s = 0, cur_h = 0, cur_w = 0;
    int cur_pre_h = 0, cur_pre_w = 0, cur_out_h = 0, cur_out_w = 0;
    int cur_use_fp16 = -2;
    unsigned cur_bits = 0;
    Options opts;

    bool ensure_runtime(int s, int h, int w, unsigned bits, int pre_h = 0,
                        int pre_w = 0, int out_h = 0, int out_w = 0,
                        int use_fp16 = -1) {
        if (runtime && cur_s == s && cur_h == h && cur_w == w &&
            cur_bits == bits && cur_pre_h == pre_h && cur_pre_w == pre_w &&
            cur_out_h == out_h && cur_out_w == out_w &&
            cur_use_fp16 == use_fp16)
            return true;
        if ((bits & kGeomPriorDepth) && model &&
            model->meta.architecture == "pi3x" &&
            backend.name.rfind("Vulkan", 0) == 0 && opts.f32_accuracy == 0) {
            set_last_error("pi3x depth prior on Vulkan requires the F32 "
                           "accuracy profile (mapggml_options_set_f32_accuracy"
                           "(..., 1), the default)");
            return false;
        }
        runtime.reset();
        cur_s = cur_h = cur_w = 0;
        cur_pre_h = cur_pre_w = cur_out_h = cur_out_w = 0;
        cur_use_fp16 = -2;
        cur_bits = 0;
        RuntimeOptions ropts;
        ropts.geom_priors = bits;
        ropts.return_per_step = opts.return_per_step != 0;
        ropts.moge_use_fp16 = use_fp16;
        ropts.moge_pre_height = pre_h;
        ropts.moge_pre_width = pre_w;
        ropts.out_height = out_h;
        ropts.out_width = out_w;
        runtime.reset(new VGGTRuntime(*model, backend, s, h, w, ropts));
        if (!runtime->valid()) {
            runtime.reset();
            return false;
        }
        cur_s = s;
        cur_h = h;
        cur_w = w;
        cur_pre_h = pre_h;
        cur_pre_w = pre_w;
        cur_out_h = out_h;
        cur_out_w = out_w;
        cur_use_fp16 = use_fp16;
        cur_bits = bits;
        return true;
    }
};

unsigned prior_bits_of(const mapggml_prior_inputs* p) {
    if (!p) return 0;
    unsigned b = 0;
    if (p->rays || p->intrinsics) b |= kGeomPriorRays;
    if (p->depth || p->depth_z) b |= kGeomPriorDepth;
    if (p->poses || (p->pose_quats && p->pose_trans)) b |= kGeomPriorPoses;
    return b;
}

// Fill `out` from a successful VGGTOutputs. All host-facing buffers are
// malloc'd copies (the C++ vectors die with the caller's stack frame).
void assemble_result(const GGUFModel& model, const VGGTOutputs& o, int S,
                     int H, int W, double preprocess_ms, double inference_ms,
                     double e2e_ms, mapggml_result* out) {
    auto dup = [](const std::vector<float>& v) -> float* {
        if (v.empty()) return nullptr;
        float* p = (float*)malloc(v.size() * sizeof(float));
        if (p) memcpy(p, v.data(), v.size() * sizeof(float));
        return p;
    };

    out->n_views = S;
    out->height = o.out_h > 0 ? o.out_h : H;
    out->width = o.out_w > 0 ? o.out_w : W;
    out->architecture = model.meta.architecture.c_str();

    const std::string& arch = model.meta.architecture;
    if (arch == "pi3" || arch == "pi3x" || arch == "mapanything") {
        out->pose = dup(o.camera_poses);
        out->pose_stride = 16;
    } else if (arch == "dust3r") {
        out->pose = nullptr;
        out->pose_stride = 0;
    } else {  // vggt_omega / vggt
        out->pose = dup(o.pose_enc);
        out->pose_stride = 9;
    }
    // Depth. The pi3 family (pi3 / pi3x) has NO dedicated depth head — the
    // contract in capi.h is "camera-frame z of the local points", and
    // Pi3Impl::run() therefore leaves VGGTOutputs::depth empty. cli.cpp
    // applies exactly this fallback when it writes .depth.bin; without it
    // here every host-side depth read saw a NULL pointer (test_capi's
    // multi-run memcmp crashed inside __memcmp with both operands NULL).
    if (o.depth.empty() && !o.local_points.empty()) {
        const size_t n = o.local_points.size() / 3;
        std::vector<float> dz(n);
        for (size_t i = 0; i < n; i++) dz[i] = o.local_points[3 * i + 2];
        out->depth = dup(dz);
    } else {
        out->depth = dup(o.depth);
    }
    // vggt family depth_conf vs pi3/dust3r conf — both land in `conf` with
    // the semantics documented in capi.h
    out->conf = dup(o.depth_conf.empty() ? o.conf : o.depth_conf);
    out->local_points = dup(o.local_points);
    out->points = dup(o.world_points);
    out->mask = dup(o.mask);
    if (!o.metric_scales.empty()) {
        out->scale = dup(o.metric_scales);
    } else if (o.metric_scale > 0.0f) {
        float* p = (float*)malloc(sizeof(float));
        if (p) *p = o.metric_scale;
        out->scale = p;
    } else {
        out->scale = nullptr;
    }
    out->text_embedding = dup(o.text_embedding);
    out->text_embedding_dim = (int32_t)o.text_embedding.size();
    out->ray_directions = dup(o.ray_directions);
    out->depth_along_ray = dup(o.depth_along_ray);
    out->depth_z = dup(o.depth_z);
    // mapanything: official infer() recovered pixel K; moge2/moge3:
    // normalized K (existing contract); other architectures leave it empty.
    out->intrinsics = dup(o.intrinsics);
    out->non_ambiguous_mask = dup(o.non_ambiguous_mask);
    out->non_ambiguous_mask_logits = dup(o.non_ambiguous_mask_logits);
    // MoGe-3 normal head (official infer() `normal`); empty/NULL otherwise.
    out->normal = dup(o.normal);
    // MoGe-3 official infer(return_per_step=True) per-step outputs.
    out->point_steps = (int32_t)o.point_steps;
    out->points_per_step = dup(o.points_per_step);
    out->depth_per_step = dup(o.depth_per_step);
    out->intrinsics_per_step = dup(o.intrinsics_per_step);

    out->timings.preprocess_ms = preprocess_ms;
    out->timings.inference_ms = inference_ms;
    out->timings.postprocess_ms = std::max(0.0, e2e_ms - preprocess_ms -
                                                    inference_ms);
    out->timings.e2e_ms = e2e_ms;
}

bool moge_any(const MoGeInferOptions& mo) {
    return mo.force_projection != -1 || mo.apply_mask != -1 ||
           mo.refine_steps != -1 || mo.use_fp16 != -1 ||
           mo.return_per_step != -1;
}

bool valid_moge_opts(const MoGeInferOptions& mo) {
    auto tri = [](int v) { return v == -1 || v == 0 || v == 1; };
    return tri(mo.force_projection) && tri(mo.apply_mask) &&
           tri(mo.use_fp16) && tri(mo.return_per_step) &&
           mo.refine_steps >= -1;
}

int run_common(Ctx* c, std::vector<float>& frames, int S, int graph_h,
               int graph_w, int pre_h, int pre_w, int out_h, int out_w,
               const mapggml_prior_inputs* priors, double preprocess_ms,
               double t_entry, mapggml_result* out) {
    if (!out) {
        set_last_error("result pointer is NULL");
        return -1;
    }
    const unsigned bits = prior_bits_of(priors);
    const float fov_x = priors ? priors->fov_x_deg : 0.0f;
    MoGeInferOptions mopts;
    const bool has_mo_struct = priors && priors->moge;
    if (has_mo_struct) {
        mopts.force_projection = priors->moge->force_projection;
        mopts.apply_mask = priors->moge->apply_mask;
        mopts.refine_steps = priors->moge->refine_steps;
        mopts.use_fp16 = priors->moge->use_fp16;
        mopts.return_per_step = priors->moge->return_per_step;
    }
    const bool mo_any = moge_any(mopts);
    if (priors && bits == 0 && fov_x == 0.0f && !has_mo_struct) {
        set_last_error("prior inputs incomplete (pose_quats/pose_trans must "
                       "be paired)");
        return -1;
    }
    if (!valid_moge_opts(mopts)) {
        set_last_error("invalid MoGe infer option value (expected -1/0/1, "
                       "refine_steps >= -1)");
        return -1;
    }
    const std::string& arch = c->model->meta.architecture;
    if (bits != 0 && arch != "mapanything" && arch != "pi3x") {
        set_last_error(("architecture '" + arch +
                        "' does not support geometric priors").c_str());
        return -1;
    }
    if (mo_any && arch != "moge2" && arch != "moge3") {
        set_last_error(("MoGe infer options are only supported by "
                        "moge2/moge3 (got '" + arch + "')").c_str());
        return -1;
    }
    if (fov_x != 0.0f) {
        if (!(std::isfinite(fov_x) && fov_x > 0.0f && fov_x < 180.0f)) {
            set_last_error("fov_x_deg must be a finite value in (0, 180) "
                           "degrees");
            return -1;
        }
        if (arch != "moge2" && arch != "moge3") {
            set_last_error(("architecture '" + arch +
                            "' does not support fov_x_deg").c_str());
            return -1;
        }
        if (bits != 0) {
            set_last_error("fov_x_deg cannot be combined with geometric "
                           "prior buffers");
            return -1;
        }
    }
    if (!c->ensure_runtime(S, graph_h, graph_w, bits, pre_h, pre_w, out_h,
                           out_w, mopts.use_fp16)) {
        set_last_error("runtime build failed for the requested geometry");
        return -1;
    }
    GeometricInputs geom;
    if (priors) {
        geom.rays = priors->rays;
        geom.intrinsics = priors->intrinsics;
        geom.depth = priors->depth;
        geom.depth_z = priors->depth_z;
        geom.poses = priors->poses;
        geom.pose_quats = priors->pose_quats;
        geom.pose_trans = priors->pose_trans;
        geom.is_metric_scale = priors->is_metric_scale;
        geom.use_rays = priors->use_rays;
        geom.use_depth = priors->use_depth;
        geom.use_poses = priors->use_poses;
        geom.ignore_depth_scale = priors->ignore_depth_scale != 0;
        geom.ignore_pose_scale = priors->ignore_pose_scale != 0;
        geom.fov_x_deg = fov_x;
    }
    geom.moge = mopts;
    VGGTOutputs o;
    const double t_inf0 = steady_ms();
    const bool use_geom = bits != 0 || fov_x != 0.0f || has_mo_struct;
    if (!c->runtime->run(frames.data(), use_geom ? &geom : nullptr, o)) {
        set_last_error("inference failed");
        return -1;
    }
    const double t_inf1 = steady_ms();
    std::memset(out, 0, sizeof(*out));
    assemble_result(*c->model, o, S, graph_h, graph_w, preprocess_ms,
                    t_inf1 - t_inf0, steady_ms() - t_entry, out);
    t_last_error.clear();
    return 0;
}

}  // namespace

// ---- lifecycle ----

int mapggml_abi_version(void) { return MAPGGML_CAPI_ABI_VERSION; }

mapggml_options* mapggml_options_new(void) {
    try {
        return (mapggml_options*)(new Options());
    } catch (...) {
        return nullptr;
    }
}

void mapggml_options_free(mapggml_options* opts) {
    delete (Options*)opts;
}

void mapggml_options_set_device(mapggml_options* opts, const char* device) {
    if (!opts || !device || !*device) return;
    ((Options*)opts)->device = device;
}

void mapggml_options_set_threads(mapggml_options* opts, int n_threads) {
    if (!opts || n_threads < 0) return;
    ((Options*)opts)->threads = n_threads;
}

void mapggml_options_set_image_size(mapggml_options* opts, int image_size) {
    if (!opts || image_size < 0) return;
    ((Options*)opts)->image_size = image_size;  // 0 = model default
}

void mapggml_options_set_resize_mode(mapggml_options* opts, const char* mode) {
    if (!opts || !mode || !*mode) return;
    if (std::string(mode) != "balanced" && std::string(mode) != "max_size")
        return;
    ((Options*)opts)->resize_mode = mode;
}

void mapggml_options_set_f32_accuracy(mapggml_options* opts, int enable) {
    if (!opts || enable < 0) return;
    ((Options*)opts)->f32_accuracy = enable ? 1 : 0;
}

void mapggml_options_set_return_per_step(mapggml_options* opts, int enable) {
    if (!opts || enable < 0) return;
    ((Options*)opts)->return_per_step = enable ? 1 : 0;
}

void mapggml_options_set_resolution_level(mapggml_options* opts, int level) {
    if (!opts || level < 0) return;
    ((Options*)opts)->resolution_level = level;
}

void mapggml_options_set_num_tokens(mapggml_options* opts, int num_tokens) {
    if (!opts || num_tokens < 0) return;
    ((Options*)opts)->num_tokens = num_tokens;
}

void* mapggml_load(const char* gguf_path, const mapggml_options* opts) {
    if (!gguf_path || !*gguf_path) {
        set_last_error("gguf_path is NULL or empty");
        return nullptr;
    }
    try {
        Ctx* c = new Ctx();
        if (opts) c->opts = *(const Options*)opts;
        BackendOptions bopts;
        bopts.device = c->opts.device;
        bopts.cpu_threads = c->opts.threads;
        bopts.vulkan_f32_accuracy = c->opts.f32_accuracy != 0;
        // f32_accuracy = 0 means "no accuracy profile", which also restores
        // TF32 tensor-core F32 GEMMs. The default (1) leaves them disabled,
        // matching BackendOptions and the CLI.
        bopts.cuda_f32_accuracy = c->opts.f32_accuracy != 0;
        c->backend = init_backend(bopts);
        c->model = load_gguf(gguf_path);
        if (!c->model) {
            set_last_error("failed to load GGUF (see the process log)");
            delete c;
            return nullptr;
        }
        // early architecture check: create_builder logs the registered keys
        // when the GGUF's general.architecture is unknown
        auto probe = create_builder(c->model->meta.architecture);
        if (!probe) {
            set_last_error(("unknown architecture '" +
                            c->model->meta.architecture + "'")
                               .c_str());
            delete c;
            return nullptr;
        }
        t_last_error.clear();
        return c;
    } catch (const std::exception& e) {
        set_last_error(e.what());
        return nullptr;
    } catch (...) {
        set_last_error("unknown failure during load");
        return nullptr;
    }
}

void mapggml_ctx_free(void* ctx) { delete (Ctx*)ctx; }

// ---- inference ----

int mapggml_run_frames_priors(void* ctx, const float* frames_f32,
                              int n_views, int height, int width,
                              const mapggml_prior_inputs* priors,
                              mapggml_result* out) {
    Ctx* c = (Ctx*)ctx;
    if (!c || !frames_f32 || n_views <= 0 || height <= 0 || width <= 0) {
        set_last_error("run_frames: invalid arguments");
        return -1;
    }
    try {
        const double t0 = steady_ms();
        std::vector<float> frames(
                frames_f32, frames_f32 + (size_t)n_views * 3 * height * width);
        return run_common(c, frames, n_views, height, width, 0, 0, 0, 0,
                          priors, steady_ms() - t0, t0, out);
    } catch (const std::exception& e) {
        set_last_error(e.what());
        return -1;
    } catch (...) {
        set_last_error("unknown failure in run_frames_priors");
        return -1;
    }
}

int mapggml_run_frames(void* ctx, const float* frames_f32, int n_views,
                       int height, int width, mapggml_result* out) {
    return mapggml_run_frames_priors(ctx, frames_f32, n_views, height, width,
                                     nullptr, out);
}

int mapggml_run_images_priors(void* ctx, const mapggml_image_view* views,
                              int n_views, const mapggml_prior_inputs* priors,
                              mapggml_result* out) {
    Ctx* c = (Ctx*)ctx;
    if (!c || !views || n_views <= 0) {
        set_last_error("run_images: invalid arguments");
        return -1;
    }
    try {
        const double t0 = steady_ms();
        std::vector<float> frames;
        int H = 0, W = 0;
        const int patch = c->model->meta.patch_size;
        const std::string& arch = c->model->meta.architecture;
        if (arch == "moge2" || arch == "moge3") {
            // Official infer() image protocol: raw image at its original size
            // -> round() encoder grid via in-graph bilinear antialias=True ->
            // head output resized back to the original size. All views must
            // share one (H,W) for the official batched forward.
            if (!load_images_raw_views(views, n_views, frames, H, W)) {
                set_last_error("image decoding failed (MoGe run_images "
                               "requires all views to share one size)");
                return -1;
            }
            int range[2] = {1200, 3600};
            if (c->model->meta.moge_tokens_range.size() == 2) {
                range[0] = c->model->meta.moge_tokens_range[0];
                range[1] = c->model->meta.moge_tokens_range[1];
            }
            int encH = 0, encW = 0, ntoks = 0;
            if (!moge_official_grid(H, W, patch, range,
                                    c->opts.resolution_level, c->opts.num_tokens,
                                    encH, encW, ntoks)) {
                set_last_error("official MoGe input grid failed");
                return -1;
            }
            log_info("moge images: %d raw %dx%d -> encoder %dx%d "
                     "(resolution_level=%d num_tokens=%d)",
                     n_views, W, H, encW, encH, c->opts.resolution_level,
                     ntoks);
            return run_common(c, frames, n_views, encH, encW, H, W, H, W,
                              priors, steady_ms() - t0, t0, out);
        }
        int image_size = c->opts.image_size;
        if (image_size <= 0)
            image_size = mapggml_default_image_size(c);
        if (image_size % patch != 0) {
            // keep the official invariant: resolution divisible by patch
            image_size = (image_size / patch) * patch;
            if (image_size < patch) image_size = patch;
        }
        if (!load_images_official_views(views, n_views, image_size, patch,
                                        frames, H, W,
                                        c->opts.resize_mode)) {
            set_last_error("image preprocessing failed");
            return -1;
        }
        {  // solid-color sanity: first pixels of each channel plane. Index
           // every probe through H/W — the row-517 probe used to be hardcoded
           // and read past the end of `frames` for any image_size < 518.
            const size_t HW = (size_t)H * W;
            const size_t y_mid = (size_t)(H / 2) * W;
            const size_t y_last = (size_t)(H - 1) * W;
            char buf[220];
            std::snprintf(
                buf, sizeof(buf),
                "preproc H=%d W=%d y0x0=%.4f y1x0=%.4f ymidx0=%.4f ylastx0=%.4f "
                "c1y0x0=%.4f c2y0x0=%.4f",
                H, W, frames[0], frames[HW + W], frames[y_mid], frames[y_last],
                frames[HW], frames[2 * HW]);
            log_info("%s", buf);
        }
        return run_common(c, frames, n_views, H, W, 0, 0, 0, 0, priors,
                          steady_ms() - t0, t0, out);
    } catch (const std::exception& e) {
        set_last_error(e.what());
        return -1;
    } catch (...) {
        set_last_error("unknown failure in run_images_priors");
        return -1;
    }
}

int mapggml_run_images(void* ctx, const mapggml_image_view* views,
                       int n_views, mapggml_result* out) {
    return mapggml_run_images_priors(ctx, views, n_views, nullptr, out);
}

int mapggml_patch_size(void* ctx) {
    Ctx* c = (Ctx*)ctx;
    return c && c->model ? c->model->meta.patch_size : 0;
}

int mapggml_default_image_size(void* ctx) {
    Ctx* c = (Ctx*)ctx;
    if (!c || !c->model) return 0;
    const std::string& arch = c->model->meta.architecture;
    // dust3r ships a 512_dpt checkpoint; the omega 512/416 variants name
    // their nominal resolution; everything else gates at 518
    if (arch == "dust3r") return 512;
    if (arch == "vggt_omega") return 512;
    return 518;
}

void mapggml_result_free(mapggml_result* r) {
    if (!r) return;
    free((void*)r->pose);
    free((void*)r->depth);
    free((void*)r->conf);
    free((void*)r->local_points);
    free((void*)r->points);
    free((void*)r->mask);
    free((void*)r->scale);
    free((void*)r->text_embedding);
    free((void*)r->ray_directions);
    free((void*)r->depth_along_ray);
    free((void*)r->depth_z);
    free((void*)r->intrinsics);
    free((void*)r->non_ambiguous_mask);
    free((void*)r->non_ambiguous_mask_logits);
    free((void*)r->normal);
    free((void*)r->points_per_step);
    free((void*)r->depth_per_step);
    free((void*)r->intrinsics_per_step);
    std::memset(r, 0, sizeof(*r));
}

void mapggml_free_buffer(void* p) { free(p); }

const char* mapggml_last_error(void) { return t_last_error.c_str(); }

// ---- device enumeration (delegates to the backend layer) ----

int mapggml_device_count(void) { return backend_device_count(); }

const mapggml_device_info* mapggml_device_at(int index) {
    return (const mapggml_device_info*)backend_device_at(index);
}

const char* mapggml_auto_device_order(void) {
    return backend_auto_device_order();
}

int mapggml_device_available(const char* device) {
    return backend_device_available(device);
}

int mapggml_warmup_backend(const char* device) {
    try {
        // default accuracy profile — the same one mapggml_load applies when
        // the caller leaves f32_accuracy at its default
        BackendOptions bopts;
        bopts.device = device ? device : "auto";
        Backend be = init_backend(bopts);
        return be.handle ? 0 : -1;
    } catch (...) {
        return -1;
    }
}
