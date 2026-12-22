// ----------------------------------------------------------------------------
// mapggml C ABI — integration surface for host applications (ACloudViewer
// AICore, plugins, Python bindings). Mirrors the AICore C-API contract:
// opaque contexts, explicit options, typed results with release functions,
// thread-local last_error, borrowed stride-aware image views, and NO
// environment variables for logic control. No STL, Qt, OpenCV, exceptions,
// or ggml types cross this boundary.
// ----------------------------------------------------------------------------
#ifndef MAPGGML_CAPI_H
#define MAPGGML_CAPI_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(MAPGGML_SHARED)
#ifdef MAPGGML_BUILD
#define MAPGGML_CAPI __declspec(dllexport)
#else
#define MAPGGML_CAPI __declspec(dllimport)
#endif
#elif defined(MAPGGML_BUILD)
#define MAPGGML_CAPI __attribute__((visibility("default")))
#else
#define MAPGGML_CAPI
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Binary contract of this header. The implementation returns it; bump when
 * any struct layout or function signature changes. */
#define MAPGGML_CAPI_ABI_VERSION 5
MAPGGML_CAPI int mapggml_abi_version(void);

/* ---- borrowed image view (layout-compatible with AICore's
 * aicore_image_view: a host adapter can convert field by field) ---- */

typedef enum mapggml_image_format {
    MAPGGML_IMAGE_RGB8 = 1,
    MAPGGML_IMAGE_RGBA8 = 2,
    MAPGGML_IMAGE_GRAY8 = 3,
    MAPGGML_IMAGE_BGR8 = 4,
    MAPGGML_IMAGE_BGRA8 = 5
} mapggml_image_format;

typedef struct mapggml_image_view {
    const uint8_t* data;        /* borrowed, read-only, alive for the call */
    int32_t width;
    int32_t height;
    size_t row_stride_bytes;    /* bytes between consecutive rows */
    mapggml_image_format format;
} mapggml_image_view;

/* ---- optional geometric inputs (mapanything / pi3x priors, MoGe fov_x) ----
 * All buffers are borrowed for the duration of the call, flat row-major f32
 * in the official torch per-view layout (view first), matching the preprocessed
 * geometry width/height of the call (for mapggml_run_images: the model's
 * processed H/W, not the raw image dimensions). Every pointer is optional.
 * Supplying any pointer prior requires the architecture to support it
 * (mapanything or pi3x); MoGe-2 / MoGe-3 accept only `fov_x_deg` and the
 * optional `moge` infer-options pointer and reject pointer priors; other
 * architectures reject explicit settings instead of ignoring the inputs.
 * `fov_x_deg` cannot be combined with pointer priors. */
/* MoGe-2 / MoGe-3 official infer() switches (all -1 = official default or
 * GGUF metadata). Used via mapggml_prior_inputs.moge below. */
typedef struct mapggml_moge_infer_options {
    /* -1/1 = True (official default: rebuild points from depth+intrinsics),
     * 0 = False (keep affine points with the z shift). */
    int32_t force_projection;
    /* -1/1 = True (official default: +inf outside mask for points/depth,
     * zero outside mask for normal), 0 = False (unmasked finite maps). */
    int32_t apply_mask;
    /* -1 = GGUF metadata moge3.refine_steps; >=0 = official
     * infer(refine_steps=...) runtime override (MoGe-3; 0 disables). */
    int32_t refine_steps;
    /* -1 = auto (GGUF tier native), 0 = force F32 compute path,
     * 1 = force F16 autocast-like compute path (official
     * infer(use_fp16=...); GPU backends). */
    int32_t use_fp16;
    /* -1 = mapggml_options_set_return_per_step value; 0/1 per-call override
     * (MoGe-3). */
    int32_t return_per_step;
} mapggml_moge_infer_options;

typedef struct mapggml_prior_inputs {
    /* Camera-frame ray directions [n * H * W * 3] (unit or raw; normalized
     * internally like official preprocessing). Alternative to intrinsics. */
    const float* rays;
    /* Pixel-coordinate pinhole intrinsics [n * 3 * 3] row-major. */
    const float* intrinsics;
    /* Depth along the camera ray [n * H * W] (mapanything depth_along_ray /
     * pi3x depths); values <= 0 are treated as invalid. */
    const float* depth;
    /* Z depth [n * H * W] (mapanything official infer depth_z input; needs
     * rays/intrinsics). Used when depth is NULL. */
    const float* depth_z;
    /* Camera-to-world pose quaternions [n * 4] xyzw and translations [n * 3]
     * (official forward input), or a 4x4 c2w matrix stack [n * 16]. */
    const float* pose_quats;
    const float* pose_trans;
    const float* poses;
    /* Per-view flags [n]; NULL means all views active (or metric_scale all
     * true for is_metric_scale). */
    const uint8_t* is_metric_scale;
    const uint8_t* use_rays;
    const uint8_t* use_depth;
    const uint8_t* use_poses;
    /* Official mapanything infer() metric-scale ignore switches. */
    int32_t ignore_depth_scale;
    int32_t ignore_pose_scale;
    /* MoGe-2 / MoGe-3 only: known horizontal camera field of view in
     * degrees (official infer(fov_x=...)), strict range (0, 180). The host
     * postprocess fixes focal from this FoV and solves only the z shift
     * (same as the official infer); 0 disables the override (default:
     * focal is estimated from the point map). Must be the only prior field
     * supplied; other architectures reject it. */
    float fov_x_deg;
    /* Optional MoGe-2 / MoGe-3 official infer() switches (NULL preserves
     * defaults: force_projection=1, apply_mask=1, refine_steps=metadata,
     * use_fp16=auto). Other architectures reject explicit non-default
     * values; may be supplied alone (no pointer priors) on MoGe. */
    const mapggml_moge_infer_options* moge;
} mapggml_prior_inputs;

/* ---- options (opaque, heap-allocated, value semantics; all setters are
 * no-ops on NULL and ignore invalid values, keeping the previous state) ---- */

typedef struct mapggml_options mapggml_options;

MAPGGML_CAPI mapggml_options* mapggml_options_new(void);
MAPGGML_CAPI void mapggml_options_free(mapggml_options* opts);

/* "auto|cpu|cuda|vulkan|metal" or an instance name such as "CUDA0".
 * NULL/empty keeps the current value. "auto" picks the first available
 * compiled-in backend (CUDA -> Metal -> Vulkan -> CPU). */
MAPGGML_CAPI void mapggml_options_set_device(mapggml_options* opts,
                                             const char* device);
/* 0 = backend default thread count (CPU backend only). */
MAPGGML_CAPI void mapggml_options_set_threads(mapggml_options* opts,
                                              int n_threads);
/* Preprocess longest-side target before inference for non-MoGe models.
 * 0 (the default) uses the checkpoint's nominal resolution
 * (mapggml_default_image_size); non-zero values are clamped to a patch
 * multiple. Matches the official demo image_resolution. Ignored by the MoGe
 * image entry points, which use the official infer() image protocol
 * (resolution_level / num_tokens options below). */
MAPGGML_CAPI void mapggml_options_set_image_size(mapggml_options* opts,
                                                 int image_size);
/* "balanced" (official default) or "max_size". NULL/empty keeps the current
 * value. Only affects the non-MoGe image-view entry points; MoGe uses the
 * official raw-image infer() protocol. */
MAPGGML_CAPI void mapggml_options_set_resize_mode(mapggml_options* opts,
                                                  const char* mode);
/* f32-accuracy profile for the GPU backends (default 1, torch parity):
 * disables ggml-vulkan's fp16/coop-mat shader paths and selects exact-F32
 * cuBLAS GEMMs. Consumed once at the first backend device init; 0 opts into
 * the fast (drift-prone) kernels. Required (i.e. must stay 1) for pi3x
 * depth priors on Vulkan: the official DINOv2 depth backbone's deep
 * residuals (~5e3) diverge under the fp16 shader profile; run_*_priors
 * with depth on pi3x/Vulkan rejects f32_accuracy=0. */
MAPGGML_CAPI void mapggml_options_set_f32_accuracy(mapggml_options* opts,
                                                   int enable);
/* MoGe-3: populate mapggml_result's per-step outputs (official
 * infer(return_per_step=True)); default 0. Ignored by other architectures. */
MAPGGML_CAPI void mapggml_options_set_return_per_step(mapggml_options* opts,
                                                      int enable);
/* MoGe image entry points (mapggml_run_images*): official infer()
 * resolution_level (default 9). Ignored by other architectures and by the
 * preprocessed-frames entry points. */
MAPGGML_CAPI void mapggml_options_set_resolution_level(mapggml_options* opts,
                                                       int level);
/* MoGe image entry points: explicit official infer() num_tokens override;
 * 0 (default) derives it from resolution_level and the checkpoint range. */
MAPGGML_CAPI void mapggml_options_set_num_tokens(mapggml_options* opts,
                                                 int num_tokens);

/* ---- context lifecycle ---- */

/* Load a GGUF checkpoint. The architecture (vggt_omega / vggt / pi3 / pi3x /
 * mapanything / dust3r / pi4 / moge2 / moge3) is detected from the GGUF and
 * dispatched internally: ONE context type serves all nine models. The
 * checkpoint's mean/std travels
 * in the GGUF and is applied as the first graph op. NULL on failure (see
 * mapggml_last_error). opts may be NULL (all defaults). */
MAPGGML_CAPI void* mapggml_load(const char* gguf_path,
                                const mapggml_options* opts);
/* Contexts are not thread-safe: serialize run calls (one worker at a time),
 * distinct contexts may run concurrently. */
MAPGGML_CAPI void mapggml_ctx_free(void* ctx);

/* ---- inference ---- */

/* Common wall-clock timings (semantics follow AICore's pipeline timings:
 * preprocess = decode/resize/normalize + graph-input preparation;
 * inference = input upload + graph execution + readback; postprocess =
 * typed-result construction; e2e = entry until the result is ready). */
typedef struct mapggml_timings {
    double preprocess_ms;
    double inference_ms;
    double postprocess_ms;
    double e2e_ms;
} mapggml_timings;

/* Typed result for one multi-view inference. Buffer ownership: every
 * non-const pointer was malloc'd by the library and is released by
 * mapggml_result_free (safe on NULL). Which fields are populated is an
 * architecture property — see the per-family notes below. */
typedef struct mapggml_result {
    int32_t n_views;
    int32_t height;         /* processed geometry (dense outputs) */
    int32_t width;
    const char* architecture; /* "vggt_omega" "vggt" "pi3" "pi3x"
                                 "mapanything" "dust3r" "moge2" "moge3";
                                 owned by the context — valid until
                                 mapggml_ctx_free */
    mapggml_timings timings;

    /* Camera outputs — three families:
     *   vggt_omega / vggt : pose_stride = 9, pose = pose_enc [n*9]
     *                       (absT 3 + quaternion 4 + FoV 2, FoV = relu+0.01)
     *   pi3 / pi3x / mapanything : pose_stride = 16, pose = camera-to-world
     *                       4x4 row-major [n*16] (translation in flat
     *                       3/7/11; pi3 family pose is orthogonalized
     *                       host-side from the raw head output)
     *   dust3r : pose_stride = 0, pose = NULL (no pose head; the official
     *                       poses come from an out-of-network optimizer) */
    const float* pose;
    int32_t pose_stride;      /* floats per view: 9 / 16 / 0 */

    /* Dense depth [n*H*W] view-major. vggt family: the dedicated depth head
     * (exp of logits). pi3 family: camera-frame z of the local points (the
     * official convention). dust3r: camera-frame z of the pointmaps. */
    const float* depth;

    /* Confidence. vggt family: depth_conf [n*H*W] = 1+exp(logits).
     * pi3 family: conf [n*H*W] holds RAW logits (sigmoid for probabilities).
     * dust3r: conf [n*H*W] = 1+exp. NULL when the model has none. */
    const float* conf;

    /* Per-view local pointmaps [n*H*W*3] (camera frame, xyz).
     * pi3 / pi3x / mapanything / dust3r only (NULL for vggt family).
     * dust3r: BOTH views live in view1's frame (s0 = head1 self-view,
     * s1 = head2 other-view). */
    const float* local_points;

    /* World/common-frame pointmaps [n*H*W*3]. vggt-1b: the official point
     * head (view0 frame). mapanything: the common-frame points. dust3r:
     * view2's pointmap in view1's frame (companion of local_points[1]).
     * NULL when the model has no point head. */
    const float* points;

    /* mapanything: sigmoid mask probability [n*H*W]; moge2/moge3: binary
     * validity mask 0/1 [n*H*W] (moge3 folds the official depth>0 gate). */
    const float* mask;
    /* mapanything: metric scale, exp of the scale-token head ([1] = [n]).
     * moge2 / moge3: per-view metric scale, exp of the scale-token head
     * ([n_views], view-major; [1] when n_views == 1). */
    const float* scale;
    /* vggt-omega text-alignment variant only: L2-normalized language-aligned
     * embedding [2048]. Empty (NULL, 0) otherwise. */
    const float* text_embedding;
    int32_t text_embedding_dim;

    /* ---- official multimodal data outputs (mapanything / pi3x) ----
     * NULL when the architecture does not supply the field. Layouts are
     * view-major row-major floats. */
    /* Unit camera-frame ray directions [n*H*W*3] (pi3x / mapanything). */
    const float* ray_directions;
    /* Metric depth along the camera ray [n*H*W]. */
    const float* depth_along_ray;
    /* Camera-frame z depth [n*H*W] (mapanything depth_z; pi3x local z). */
    const float* depth_z;
    /* Camera intrinsics [n*3*3] row-major: mapanything pinhole K recovered
     * from ray directions (official infer() postprocess, pixel coordinates);
     * moge2/moge3 normalized K (existing contract). NULL for pi3/pi3x etc. */
    const float* intrinsics;
    /* mapanything official raw mask outputs: thresholded >0.5 bool as 0/1
     * [n*H*W] and the raw logits [n*H*W] (mapanything only). */
    const float* non_ambiguous_mask;
    const float* non_ambiguous_mask_logits;
    /* L2-normalized normal map [n*H*W*3] (moge3; official infer() `normal`,
     * zero outside the validity mask). NULL for every other model. */
    const float* normal;
    /* MoGe-3 optional per-step outputs (mapggml_options_set_return_per_step):
     * point_steps = refine_steps + 1 (initial + each refinement; 0 when not
     * requested or for other architectures). Step-major flat layouts:
     * points_per_step [point_steps * n*H*W*3], depth_per_step
     * [point_steps * n*H*W], intrinsics_per_step [point_steps * n*9]. */
    int32_t point_steps;
    const float* points_per_step;
    const float* depth_per_step;
    const float* intrinsics_per_step;
} mapggml_result;

/* Multi-view inference from DECODED images (borrowed views). For MoGe-2 /
 * MoGe-3 this implements the official infer() image protocol: the raw image
 * is resized in-graph to the round() encoder grid with bilinear
 * antialias=True (resolution_level / num_tokens options), the head output is
 * resized to the ORIGINAL image size, and all views must share one (H,W) for
 * the official batched forward. Other architectures keep the official
 * balanced/max_size preprocessing with white padding of mixed sizes.
 * n_views >= 1; every view must be non-NULL with positive dimensions.
 * Returns 0 ok, -1 error (mapggml_last_error). */
MAPGGML_CAPI int mapggml_run_images(void* ctx,
                                    const mapggml_image_view* views,
                                    int n_views,
                                    mapggml_result* out);

/* Multi-view inference from preprocessed frames — the bit-exact parity path
 * (same contract as the CLI --bin feed): frames_f32 is n*3*H*W floats in
 * [0,1], torch (n,3,H,W) order. The result's height/width echo H/W. MoGe-2 /
 * MoGe-3 support monocular batch n >= 1 (per-sample postprocess); the
 * convenience official image preprocessing lives in mapggml_run_images. */
MAPGGML_CAPI int mapggml_run_frames(void* ctx, const float* frames_f32,
                                    int n_views, int height, int width,
                                    mapggml_result* out);

/* Optional-input inference entry points: identical to the two calls above
 * but with an optional mapggml_prior_inputs block (NULL preserves the
 * images-only behavior exactly). Pointer priors: mapanything and pi3x;
 * MoGe-2 / MoGe-3 accept only fov_x_deg (see the struct docs). */
MAPGGML_CAPI int mapggml_run_frames_priors(
    void* ctx, const float* frames_f32, int n_views, int height, int width,
    const mapggml_prior_inputs* priors, mapggml_result* out);
/* For mapggml_run_images_priors on MoGe, an optional moge options block in
 * priors supplies the official infer() flags; it may be supplied alone (no
 * pointer priors) and combine with fov_x_deg. */
MAPGGML_CAPI int mapggml_run_images_priors(
    void* ctx, const mapggml_image_view* views, int n_views,
    const mapggml_prior_inputs* priors, mapggml_result* out);

/* Model metadata needed by hosts to pick a sane input size: patch size
 * (14 for the vggt/pi3 families, 16 for dust3r) and the checkpoint's
 * default preprocessing resolution (512 for the vggt-omega variants and
 * dust3r, 518 for the others). */
MAPGGML_CAPI int mapggml_patch_size(void* ctx);
MAPGGML_CAPI int mapggml_default_image_size(void* ctx);

/* Releases buffers owned by a result. Safe on NULL. */
MAPGGML_CAPI void mapggml_result_free(mapggml_result* r);
/* Releases any malloc'd buffer handed out by this API. Safe on NULL. */
MAPGGML_CAPI void mapggml_free_buffer(void* p);

/* ---- diagnostics ---- */

/* Last error on the calling thread (empty string when none). The pointer
 * stays valid until the next mapggml call on that thread. */
MAPGGML_CAPI const char* mapggml_last_error(void);

/* ---- backend/device enumeration (for UI dropdowns) ---- */

typedef struct {
    const char* id;      /* device string accepted by options_set_device */
    const char* label;   /* human-readable */
    int is_default;      /* 1 for the "auto" entry */
} mapggml_device_info;

/* Number of discovered devices plus the synthetic "auto" entry (>= 1). */
MAPGGML_CAPI int mapggml_device_count(void);
/* Device info at 0-based index; NULL when out of range. Pointers are valid
 * for the lifetime of the process. */
MAPGGML_CAPI const mapggml_device_info* mapggml_device_at(int index);
/* Human-readable auto-pick order, e.g. "CUDA -> Vulkan -> CPU". */
MAPGGML_CAPI const char* mapggml_auto_device_order(void);
/* 1 when the requested device resolves to an available backend. */
MAPGGML_CAPI int mapggml_device_available(const char* device);
/* Lightweight backend registration + device verification; call on the UI
 * thread before spawning a worker. Returns 0 ok, -1 unavailable. */
MAPGGML_CAPI int mapggml_warmup_backend(const char* device);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* MAPGGML_CAPI_H */
