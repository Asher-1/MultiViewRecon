// vggt-cli: run any of the six registered models from GGUF weights.
//
// Input paths (unified funnel — exactly one source; see load_frames):
//   --bin frames.bin --H h --W w --S n
//       raw f32 frames in [0,1], torch (S,3,H,W) order (the bit-exact
//       parity path, produced by the official Python loader)
//   --bin-list list.txt --H h --W w --S n
//       many frame files at ONE shape, one process: each line is
//       "<frames.bin> <out_prefix>" and the graph is built once (the
//       official-eval baseline path — a per-image process would reload the
//       1.3 GB GGUF for every sample)
//   --serve --H h --W w --S n
//       the stdin-driven variant of --bin-list: one "<frames.bin>
//       <out_prefix>" line in, one "OK" / "ERR ..." line out, weights and
//       graph stay resident across the whole session
//   --bin-u8 frames_u8.bin --H h --W w --S n
//       raw uint8 frames in [0,255] (same CHW order); a quarter of the
//       f32 payload for pipelines that already hold 8-bit captures
//   --images a.jpg [b.jpg ...] [--image-size 512]
//       [--resize-mode balanced|max_size]
//       image files (stb decode) or a directory (expanded to its image
//       files in sorted order — video frame-sequence dumps); non-MoGe
//       models use the official balanced preprocessing. MoGe-2 / MoGe-3
//       implement the official infer() image protocol instead: raw images
//       at their original size are resized in-graph to the round() encoder
//       grid with bilinear antialias=True (--resolution-level / --num-tokens)
//       and the outputs are resized back to the original image size.
//
// --timing prints a JSON phase breakdown to stderr (load / build /
// stage1..3 / total) and mirrors it into <prefix>.meta.json.
// --dump-dir / --dot feed RuntimeOptions (stage dumps are effective only
// in MAPGGML_ENABLE_DUMP=ON builds; the graph .dot export works in all
// builds).
//
// Outputs (three contract families, dispatched by the GGUF architecture —
// see FEATURE_PARITY_AUDIT.md for the family tree):
//   vggt family (vggt-omega / vggt-1b): <prefix>.pose.bin (S*9 f32,
//     pose_enc), .depth.bin, .depth_conf.bin (+ .text_embedding.bin when
//     the GGUF carries the omega TextAlignmentHead weights)
//   pi3 family (pi3/pi3x/pi4/mapanything): .pose.bin = row-major c2w 4x4 stack
//     (translation in flat 3/7/11!), .pose_raw.bin, .local_points.bin,
//     .conf.bin, .depth.bin (= local_points camera-z, emitted for a uniform
//     cross-family contract), .points.bin (+ mapanything/pi4: .mask.bin,
//     .scale.bin — pi4 emits metric translations/points and keeps the
//     metric_scale factor in .scale.bin, like mapanything)
//     multimodal models (mapanything / pi3x) also write the official
//     geometric outputs .ray_directions.bin, .depth_along_ray.bin,
//     .depth_z.bin (mapanything additionally .intrinsics.bin recovered pixel
//     K, .non_ambiguous_mask.bin >0.5, .non_ambiguous_mask_logits.bin);
//     optional prior inputs: --rays/--intrinsics/--depth/--depth-z/--poses/
//     --pose-quats/--pose-trans/--is-metric-scale (+ bin-list key=value tokens)
//   dust3r family (pair-wise, no pose head): .local_points.bin (both views
//     in view1's frame), .conf.bin, .depth.bin, .points.bin
//   moge2 family (monocular, no pose): .local_points.bin (metric camera-frame
//     point map), .depth.bin, .mask.bin, .intrinsics.bin (normalized 3x3),
//     .scale.bin (S values), (+ .normal.bin when the GGUF carries a normal
//     head). Monocular batch S>=1 is supported. Official infer() flags:
//     --apply-mask 0|1 (default 1: points/depth +inf outside the mask, normal
//     zeroed outside), --force-projection 0|1 (default 1), --fov-x deg
//     (known horizontal FoV), --refine-steps N (MoGe-3 runtime override of
//     the GGUF default; 0 disables), --use-fp16 0|1 (graph precision mode;
//     omitted = GGUF-tier native), --return-per-step (MoGe-3 per-step
//     points/depth/intrinsics), --resolution-level / --num-tokens (official
//     infer() grid for --images). --out-size h w resizes the head output to
//     the ORIGINAL image size (default = the input size for --bin; --images
//     defaults to the raw image size). The same flag names are accepted as
//     key=value tokens on --bin-list/--serve lines.
// plus <prefix>.meta.json for every family.

#include "backend.hpp"
#include "common.hpp"
#include "gguf_loader.hpp"
#include "image_io.hpp"
#include "vggt_graph.hpp"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using namespace mapggml;

namespace {

double steady_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// The one tensor the graph consumes: (S,3,H,W) f32 in [0,1], C order.
struct Frames {
    std::vector<float> data;
    int S = 0, H = 0, W = 0;
};

// Expand --images entries: a directory contributes its image files in
// sorted order (video frame-sequence dumps); anything else passes through
// as a single path.
bool expand_image_paths(const std::vector<std::string>& in,
                        std::vector<std::string>& out) {
    namespace fs = std::filesystem;
    static const char* kExts[] = {".jpg", ".jpeg", ".png", ".bmp",
                                  ".webp", ".tga", ".pgm", ".ppm"};
    for (const auto& p : in) {
        std::error_code ec;
        if (!fs::is_directory(p, ec)) {
            out.push_back(p);
            continue;
        }
        std::vector<std::string> hits;
        for (const auto& e : fs::directory_iterator(p, ec)) {
            if (!e.is_regular_file()) continue;
            std::string ext = e.path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(),
                           [](unsigned char c) { return std::tolower(c); });
            for (const char* k : kExts) {
                if (ext == k) {
                    hits.push_back(e.path().string());
                    break;
                }
            }
        }
        if (hits.empty()) {
            log_error("no image files in directory: %s", p.c_str());
            return false;
        }
        std::sort(hits.begin(), hits.end());
        out.insert(out.end(), hits.begin(), hits.end());
    }
    return true;
}

// Unified input funnel: every supported input source is normalized here,
// so nothing below this point knows where the frames came from. Exactly
// one source must be given. The checkpoint's own mean/std is applied as
// the first graph op inside the runtime (see Impl::init), NOT here —
// [0,1] is the funnel contract.
bool load_frames(const std::string& bin_f32, const std::string& bin_u8,
                 const std::vector<std::string>& image_entries, int H, int W,
                 int S_in, int image_size, int patch_size,
                 const std::string& resize_mode, Frames& fr) {
    const int n_sources = !bin_f32.empty() + !bin_u8.empty() +
                          !image_entries.empty();
    if (n_sources == 0) {
        log_error("no input: use --bin, --bin-u8 or --images");
        return false;
    }
    if (n_sources > 1) {
        log_error("--bin/--bin-u8/--images are mutually exclusive");
        return false;
    }

    if (!bin_f32.empty()) {
        if (H <= 0 || W <= 0 || S_in <= 0) {
            log_error("--bin requires --H/--W/--S");
            return false;
        }
        std::vector<uint8_t> raw = read_file_bytes(bin_f32);
        const size_t want = (size_t)S_in * 3 * H * W * sizeof(float);
        if (raw.size() != want) {
            log_error("bin size %zu != expected %zu", raw.size(), want);
            return false;
        }
        fr.S = S_in;
        fr.H = H;
        fr.W = W;
        fr.data.resize(want / sizeof(float));
        memcpy(fr.data.data(), raw.data(), want);
        return true;
    }

    if (!bin_u8.empty()) {
        if (H <= 0 || W <= 0 || S_in <= 0) {
            log_error("--bin-u8 requires --H/--W/--S");
            return false;
        }
        std::vector<uint8_t> raw = read_file_bytes(bin_u8);
        const size_t n = (size_t)S_in * 3 * H * W;
        if (raw.size() != n) {
            log_error("bin-u8 size %zu != expected %zu", raw.size(), n);
            return false;
        }
        fr.S = S_in;
        fr.H = H;
        fr.W = W;
        fr.data.resize(n);
        for (size_t i = 0; i < n; i++)
            fr.data[i] = (float)raw[i] / 255.0f;  // [0,255] -> [0,1]
        return true;
    }

    std::vector<std::string> paths;
    if (!expand_image_paths(image_entries, paths)) return false;
    // official load_and_preprocess_images equivalent; the patch size comes
    // from the GGUF so any checkpoint works
    if (!load_images_official(paths, image_size, patch_size, fr.data, fr.H,
                              fr.W, resize_mode))
        return false;
    fr.S = (int)paths.size();
    log_info("preprocessed %d image(s) -> %dx%d (%s, res=%d, patch=%d)",
             fr.S, fr.W, fr.H, resize_mode.c_str(), image_size, patch_size);
    return true;
}

// Optional geometric-prior files (multimodal models: mapanything / pi3x) and
// the MoGe optional known-FoV scalar (fov_x_deg).
struct PriorPaths {
    std::string rays, intrinsics, depth, depth_z, poses, pose_quats, pose_trans;
    int metric_scale = 1;
    bool ignore_depth_scale = false;
    bool ignore_pose_scale = false;
    float fov_x_deg = 0.0f;

    unsigned bits() const {
        unsigned b = 0;
        if (!rays.empty() || !intrinsics.empty()) b |= kGeomPriorRays;
        if (!depth.empty() || !depth_z.empty()) b |= kGeomPriorDepth;
        if (!poses.empty() || (!pose_quats.empty() && !pose_trans.empty()))
            b |= kGeomPriorPoses;
        return b;
    }
    MoGeInferOptions moge;
};

struct PriorData {
    std::vector<float> rays, intrinsics, depth, depth_z, poses, pose_quats,
        pose_trans;
    std::vector<uint8_t> metric;
};

// MoGe optional known horizontal FoV in degrees: official infer(fov_x=...)
// requires a strictly positive angle below 180 degrees.
static bool parse_fov_x(const std::string& s, float* out, const char* what) {
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0' || !std::isfinite(v) ||
        !(v > 0.0 && v < 180.0)) {
        log_error("%s must be a finite number of degrees in (0, 180), got '%s'",
                  what, s.c_str());
        return false;
    }
    *out = (float)v;
    return true;
}

static bool read_f32_exact(const std::string& path, size_t n,
                           std::vector<float>& dst) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        log_error("cannot open prior file %s", path.c_str());
        return false;
    }
    dst.resize(n);
    f.read(reinterpret_cast<char*>(dst.data()),
           (std::streamsize)(n * sizeof(float)));
    if ((size_t)f.gcount() != n * sizeof(float)) {
        log_error("%s: expected %zu f32, got %zu", path.c_str(), n,
                  (size_t)f.gcount() / sizeof(float));
        return false;
    }
    return true;
}

static bool load_prior_files(const PriorPaths& pp, int S, int H, int W,
                             PriorData& pd, GeometricInputs& g) {
    pd = PriorData{};
    g = GeometricInputs{};
    const size_t HW = (size_t)H * W;
    if (!pp.rays.empty()) {
        if (!read_f32_exact(pp.rays, (size_t)S * HW * 3, pd.rays))
            return false;
        g.rays = pd.rays.data();
    }
    if (!pp.intrinsics.empty()) {
        if (!read_f32_exact(pp.intrinsics, (size_t)S * 9, pd.intrinsics))
            return false;
        g.intrinsics = pd.intrinsics.data();
    }
    if (!pp.depth.empty()) {
        if (!read_f32_exact(pp.depth, (size_t)S * HW, pd.depth)) return false;
        g.depth = pd.depth.data();
    }
    if (!pp.depth_z.empty()) {
        if (!read_f32_exact(pp.depth_z, (size_t)S * HW, pd.depth_z))
            return false;
        g.depth_z = pd.depth_z.data();
    }
    if (!pp.poses.empty()) {
        if (!read_f32_exact(pp.poses, (size_t)S * 16, pd.poses))
            return false;
        g.poses = pd.poses.data();
    }
    if (!pp.pose_quats.empty() || !pp.pose_trans.empty()) {
        if (pp.pose_quats.empty() || pp.pose_trans.empty()) {
            log_error("--pose-quats and --pose-trans must be given together");
            return false;
        }
        if (!read_f32_exact(pp.pose_quats, (size_t)S * 4, pd.pose_quats))
            return false;
        if (!read_f32_exact(pp.pose_trans, (size_t)S * 3, pd.pose_trans))
            return false;
        g.pose_quats = pd.pose_quats.data();
        g.pose_trans = pd.pose_trans.data();
    }
    if (pp.metric_scale == 0) {
        pd.metric.assign((size_t)S, 0);
        g.is_metric_scale = pd.metric.data();
    }
    g.ignore_depth_scale = pp.ignore_depth_scale;
    g.ignore_pose_scale = pp.ignore_pose_scale;
    g.fov_x_deg = pp.fov_x_deg;
    g.moge = pp.moge;
    return true;
}

static bool parse_bool01(const std::string& s, int* out, const char* what) {
    if (s != "0" && s != "1") {
        log_error("%s must be 0 or 1, got '%s'", what, s.c_str());
        return false;
    }
    *out = s == "1" ? 1 : 0;
    return true;
}

static bool moge_opts_any(const MoGeInferOptions& mo) {
    return mo.force_projection != -1 || mo.apply_mask != -1 ||
           mo.refine_steps != -1 || mo.use_fp16 != -1 ||
           mo.return_per_step != -1;
}

// bin-list / serve line: "<frames.bin> <out_prefix> [key=value ...]"
static bool split_prior_line(const std::string& line, std::string& fpath,
                             std::string& prefix, PriorPaths& pp) {
    pp = PriorPaths{};
    std::istringstream iss(line);
    if (!(iss >> fpath >> prefix)) {
        log_error("--bin-list line needs '<frames.bin> <out_prefix> [k=v ...]': %s",
                  line.c_str());
        return false;
    }
    std::string tok;
    while (iss >> tok) {
        const size_t eq = tok.find('=');
        if (eq == std::string::npos) {
            log_error("bad prior token '%s' (expected key=value)",
                      tok.c_str());
            return false;
        }
        const std::string key = tok.substr(0, eq);
        const std::string val = tok.substr(eq + 1);
        if (key == "rays") pp.rays = val;
        else if (key == "intrinsics") pp.intrinsics = val;
        else if (key == "depth") pp.depth = val;
        else if (key == "depth_z") pp.depth_z = val;
        else if (key == "poses") pp.poses = val;
        else if (key == "pose_quats") pp.pose_quats = val;
        else if (key == "pose_trans") pp.pose_trans = val;
        else if (key == "metric")
            pp.metric_scale = std::stoi(val) != 0 ? 1 : 0;
        else if (key == "ignore_depth_scale")
            pp.ignore_depth_scale = std::stoi(val) != 0;
        else if (key == "ignore_pose_scale")
            pp.ignore_pose_scale = std::stoi(val) != 0;
        else if (key == "fov_x") {
            if (!parse_fov_x(val, &pp.fov_x_deg, "fov_x")) return false;
        } else if (key == "force_projection") {
            if (!parse_bool01(val, &pp.moge.force_projection,
                              "force_projection")) return false;
        } else if (key == "apply_mask") {
            if (!parse_bool01(val, &pp.moge.apply_mask, "apply_mask"))
                return false;
        } else if (key == "refine_steps") {
            try {
                size_t ep = 0;
                const int n = std::stoi(val, &ep);
                if (ep != val.size() || n < 0) throw std::invalid_argument("");
                pp.moge.refine_steps = n;
            } catch (...) {
                log_error("refine_steps must be a non-negative integer, got '%s'",
                          val.c_str());
                return false;
            }
        } else if (key == "use_fp16") {
            if (!parse_bool01(val, &pp.moge.use_fp16, "use_fp16"))
                return false;
        } else if (key == "return_per_step") {
            if (!parse_bool01(val, &pp.moge.return_per_step,
                              "return_per_step")) return false;
        } else {
            log_error("unknown prior token '%s'", key.c_str());
            return false;
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, bin_path, bin_u8_path, out_prefix = "/tmp/vggt";
    std::string bin_list;
    bool serve = false;
    std::vector<std::string> images;
    int H = 0, W = 0, S = 0;
    int image_size = 512;  // official demo default (per-checkpoint resolution)
    int resolution_level = 9;  // official MoGe infer() resolution_level
    int num_tokens_opt = 0;    // official MoGe infer() num_tokens override
    std::string resize_mode = "balanced";  // official default ("balanced"|"max_size")
    PriorPaths prior_paths;  // single-shot optional geometric priors
    int repeats = 1, warmup = 0, cpu_threads = 0;
    bool timing = false;
    bool cuda_tf32 = false;   // opt back into TF32 tensor-core F32 GEMMs
bool vk_coopmat2 = false; // opt back into the NV_coopmat2 Vulkan shaders
    RuntimeOptions ropts;

    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) {
                log_error("%s requires a value", what);
                exit(1);
            }
            return argv[++i];
        };
        if (a == "--model") model_path = next("--model");
        else if (a == "--bin") bin_path = next("--bin");
        else if (a == "--bin-u8") bin_u8_path = next("--bin-u8");
        else if (a == "--bin-list") bin_list = next("--bin-list");
        else if (a == "--serve") serve = true;
        else if (a == "--images") { images.push_back(next("--images")); }
        else if (a == "--H") H = std::stoi(next("--H"));
        else if (a == "--W") W = std::stoi(next("--W"));
        else if (a == "--S") S = std::stoi(next("--S"));
        else if (a == "--out-size") {  // moge2: head-output resize target
            ropts.out_height = std::stoi(next("--out-size"));
            ropts.out_width = std::stoi(next("--out-size"));
        }
        else if (a == "--return-per-step") ropts.return_per_step = true;
        else if (a == "--force-projection") {
            if (!parse_bool01(next("--force-projection"),
                              &prior_paths.moge.force_projection,
                              "--force-projection"))
                return 1;
        }
        else if (a == "--apply-mask") {
            if (!parse_bool01(next("--apply-mask"),
                              &prior_paths.moge.apply_mask, "--apply-mask"))
                return 1;
        }
        else if (a == "--use-fp16") {
            if (!parse_bool01(next("--use-fp16"),
                              &prior_paths.moge.use_fp16, "--use-fp16"))
                return 1;
        }
        else if (a == "--refine-steps") {
            const std::string v = next("--refine-steps");
            size_t ep = 0;
            int n = -1;
            try { n = std::stoi(v, &ep); } catch (...) { ep = 0; }
            if (ep != v.size() || n < 0) {
                log_error("--refine-steps must be a non-negative integer, got '%s'",
                          v.c_str());
                return 1;
            }
            prior_paths.moge.refine_steps = n;
        }
        else if (a == "--resolution-level") {
            const std::string v = next("--resolution-level");
            size_t ep = 0;
            try { resolution_level = std::stoi(v, &ep); } catch (...) { ep = 0; }
            if (ep != v.size() || resolution_level < 0) {
                log_error("--resolution-level must be a non-negative integer, got '%s'",
                          v.c_str());
                return 1;
            }
        }
        else if (a == "--num-tokens") {
            const std::string v = next("--num-tokens");
            size_t ep = 0;
            try { num_tokens_opt = std::stoi(v, &ep); } catch (...) { ep = 0; }
            if (ep != v.size() || num_tokens_opt < 0) {
                log_error("--num-tokens must be a non-negative integer, got '%s'",
                          v.c_str());
                return 1;
            }
        }
        else if (a == "--image-size") image_size = std::stoi(next("--image-size"));
        else if (a == "--resize-mode") resize_mode = next("--resize-mode");
        else if (a == "--out-prefix") out_prefix = next("--out-prefix");
        else if (a == "--rays") prior_paths.rays = next("--rays");
        else if (a == "--intrinsics") prior_paths.intrinsics = next("--intrinsics");
        else if (a == "--depth") prior_paths.depth = next("--depth");
        else if (a == "--depth-z") prior_paths.depth_z = next("--depth-z");
        else if (a == "--poses") prior_paths.poses = next("--poses");
        else if (a == "--pose-quats") prior_paths.pose_quats = next("--pose-quats");
        else if (a == "--pose-trans") prior_paths.pose_trans = next("--pose-trans");
        else if (a == "--is-metric-scale")
            prior_paths.metric_scale = std::stoi(next("--is-metric-scale")) != 0 ? 1 : 0;
        else if (a == "--ignore-depth-scale") prior_paths.ignore_depth_scale = true;
        else if (a == "--ignore-pose-scale") prior_paths.ignore_pose_scale = true;
        else if (a == "--fov-x") {
            if (!parse_fov_x(next("--fov-x"), &prior_paths.fov_x_deg,
                             "--fov-x"))
                return 1;
        }
        else if (a == "--dump-dir") ropts.dump_dir = next("--dump-dir");
        else if (a == "--dot") ropts.dot_path = next("--dot");
        else if (a == "--timing") timing = true;
        else if (a == "--tracking") ropts.tracking = true;
        else if (a == "--f16-act") ropts.f16_activations = true;
        else if (a == "--query-frame")
            ropts.query_frame = std::stoi(next("--query-frame"));
        else if (a == "--f32-accuracy") {
            // parity mode: exact-F32 attention on CUDA; the flash K/V F16
            // conversion otherwise seeds chaotic drift on quantized tiers
            // through deep decoder stacks (pi4 teaser q8_0 case). Costs
            // ~1.65x latency (moge3 p50 45.5 -> 74.1 ms), so it stays
            // opt-in. TF32 is a separate knob and is already off by
            // default (see --cuda-tf32).
            ropts.f32_accuracy = true;
        }
        else if (a == "--cuda-tf32") cuda_tf32 = true;
        else if (a == "--vk-coopmat2") vk_coopmat2 = true;
        else if (a == "--threads") cpu_threads = std::stoi(next("--threads"));
        else if (a == "--repeats") repeats = std::stoi(next("--repeats"));
        else if (a == "--warmup") warmup = std::stoi(next("--warmup"));
        else if (a == "--help" || a == "-h") {
            fprintf(stderr,
                    "usage: vggt-cli --model m.gguf (--bin frames.bin --H h "
                    "--W w --S n | --bin-u8 frames_u8.bin --H h --W w --S n |\n"
                    "                --images a.jpg [b.jpg ... | dir/])\n"
                    "                [--image-size 512] [--resize-mode balanced|max_size] "
                    "[--out-prefix p] "
                    "[--timing] [--warmup n] [--repeats n] [--threads n]\n"
                    "                [--f32-accuracy] [--cuda-tf32] [--vk-coopmat2] [--f16-act] [--tracking] "
                    "[--query-frame n] [--out-size h w] [--fov-x deg] [--return-per-step] "
                    "[--apply-mask 0|1] [--force-projection 0|1] [--refine-steps n] "
                    "[--use-fp16 0|1] [--resolution-level L] [--num-tokens N] "
                    "[--bin-list list.txt] [--serve] "
                    "[--rays f] [--intrinsics f] [--depth f] [--depth-z f] [--poses f] "
                    "[--pose-quats f --pose-trans f] [--is-metric-scale 0|1] "
                    "[--ignore-depth-scale] [--ignore-pose-scale] "
                    "[--dump-dir d] [--dot graph.dot]\n");
            return 0;
        }
        else { log_error("unknown arg: %s", a.c_str()); return 1; }
    }
    if (model_path.empty()) {
        fprintf(stderr,
                "usage: vggt-cli --model m.gguf (--bin frames.bin --H h --W w "
                "--S n | --bin-u8 f.bin --H h --W w --S n | --images a.jpg "
                "[...|dir/]) [--image-size 512] [--resize-mode "
                "balanced|max_size] [--out-prefix p] [--timing] [--warmup n] "
                "[--repeats n] [--dump-dir d] [--dot g.dot]\n");
        return 1;
    }

    const double t0 = steady_ms();
    auto model = load_gguf(model_path);
    if (!model) return 1;
    const bool fov_arch = model->meta.architecture == "moge2" ||
                          model->meta.architecture == "moge3";
    if (prior_paths.fov_x_deg != 0.0f && !fov_arch) {
        log_error("--fov-x is only supported by moge2/moge3 (got '%s')",
                  model->meta.architecture.c_str());
        return 1;
    }
    if (moge_opts_any(prior_paths.moge) && !fov_arch) {
        log_error("MoGe infer flags are only supported by moge2/moge3 (got '%s')",
                  model->meta.architecture.c_str());
        return 1;
    }
    // pi3x depth-encoder branch: the official DINOv2 depth backbone's deep
    // residuals reach ~5e3 (verified against official torch), and the
    // Vulkan fp16 shader profile's rounding makes that stack diverge
    // catastrophically (prior gate med_rel ~0.95). The F32-accuracy profile
    // (GGML_VK_DISABLE_F16 etc.) matches the official F32 forward (~6e-4).
    // Enable it for pi3x whenever a depth prior is supplied (single-shot
    // flags or any --bin-list line); --serve reads unknown lines at runtime,
    // so it enables the profile for pi3x unconditionally.
    bool pi3x_vk_f32 = false;
    if (model->meta.architecture == "pi3x") {
        if ((prior_paths.bits() & kGeomPriorDepth) != 0) pi3x_vk_f32 = true;
        if (!bin_list.empty()) {
            std::ifstream lf(bin_list);
            std::string line;
            while (std::getline(lf, line)) {
                if (line.find("depth=") != std::string::npos ||
                    line.find("depth_z=") != std::string::npos) {
                    pi3x_vk_f32 = true;
                    break;
                }
            }
        }
        if (serve) pi3x_vk_f32 = true;
    }
    // TF32 tensor-core F32 GEMMs are off by default: perf-neutral on this
    // model set and 1.2-2.9x better against the CPU floor on the gate
    // metrics (see BackendOptions::cuda_tf32). --cuda-tf32 opts back in for
    // A/B runs. The Vulkan fp16/coopmat shader disable follows
    // --f32-accuracy plus the pi3x depth-prior requirement above;
    // --vk-coopmat2 re-enables the (slower AND less accurate) NV_coopmat2
    // path for control arms.
    BackendOptions bopts;
    bopts.device = "auto";
    bopts.cpu_threads = cpu_threads;
    bopts.cuda_tf32 = cuda_tf32;
    bopts.vk_coopmat2 = vk_coopmat2;
    bopts.vulkan_f32_accuracy = ropts.f32_accuracy || pi3x_vk_f32;
    Backend be = init_backend(bopts);
    log_info("backend: %s", be.name.c_str());
    const double t1 = steady_ms();

    // unified input funnel: whatever the source, frames.data holds
    // (S,3,H,W) f32 in [0,1] from here on. MoGe --images uses the official
    // infer() preprocessing: raw images at their ORIGINAL size are resized
    // by the graph to the round() encoder grid with bilinear antialias=True,
    // and the head output is resized back to the original image size.
    Frames frames;
    if (bin_list.empty() && !serve) {
        if (!images.empty() && fov_arch) {
            if (!bin_path.empty() || !bin_u8_path.empty()) {
                log_error("--images is mutually exclusive with --bin/--bin-u8");
                return 1;
            }
            std::vector<std::string> paths;
            if (!expand_image_paths(images, paths)) return 1;
            int rawH = 0, rawW = 0;
            if (!load_images_raw(paths, frames.data, rawH, rawW)) return 1;
            frames.S = (int)paths.size();
            int range[2] = {1200, 3600};
            if (model->meta.moge_tokens_range.size() == 2) {
                range[0] = model->meta.moge_tokens_range[0];
                range[1] = model->meta.moge_tokens_range[1];
            }
            int encH = 0, encW = 0, ntoks = 0;
            if (!moge_official_grid(rawH, rawW, model->meta.patch_size,
                                    range, resolution_level, num_tokens_opt,
                                    encH, encW, ntoks))
                return 1;
            frames.H = encH;
            frames.W = encW;
            ropts.moge_pre_height = rawH;
            ropts.moge_pre_width = rawW;
            if (ropts.out_height <= 0 || ropts.out_width <= 0) {
                ropts.out_height = rawH;
                ropts.out_width = rawW;
            }
            log_info("MoGe official infer preprocessing: %d image(s) raw "
                     "%dx%d -> encoder %dx%d (resolution_level=%d "
                     "num_tokens=%d patch=%d) -> output %dx%d",
                     frames.S, rawW, rawH, encW, encH, resolution_level,
                     ntoks, model->meta.patch_size, ropts.out_width,
                     ropts.out_height);
        } else if (!load_frames(bin_path, bin_u8_path, images, H, W, S,
                                image_size, model->meta.patch_size,
                                resize_mode, frames)) {
            return 1;
        }
        S = frames.S;
        H = frames.H;
        W = frames.W;
    }
    const double t2 = steady_ms();

    VGGTOutputs out;
    if (!ropts.dump_dir.empty())
        log_info("dump-dir: %s (stage dumps are effective only in "
                 "MAPGGML_ENABLE_DUMP=ON builds)", ropts.dump_dir.c_str());
    // Lazily build the runtime for the required geometric-prior branch set.
    // A binary with fixed priors across --bin-list / --serve lines builds once.
    std::unique_ptr<VGGTRuntime> rt;
    unsigned rt_bits = ~0u;
    int rt_use_fp16 = -2;
    auto ensure_runtime = [&](unsigned bits, int use_fp16) -> bool {
        if (rt && rt_bits == bits && rt_use_fp16 == use_fp16) return true;
        if (bits != 0 && model->meta.architecture != "mapanything" &&
            model->meta.architecture != "pi3x") {
            log_error("architecture '%s' does not support geometric priors",
                      model->meta.architecture.c_str());
            return false;
        }
        if (use_fp16 != -1 && !fov_arch) {
            log_error("MoGe infer flags are only supported by moge2/moge3");
            return false;
        }
        rt.reset();
        RuntimeOptions o = ropts;
        o.geom_priors = bits;
        o.moge_use_fp16 = use_fp16;
        rt.reset(new VGGTRuntime(*model, be, S, H, W, o));
        rt_bits = bits;
        rt_use_fp16 = use_fp16;
        if (!rt->valid()) {
            rt.reset();
            return false;
        }
        return true;
    };

    // Output writer, shared by the single-shot path and --bin-list batches.
    auto write_outputs = [&](VGGTOutputs& o, const std::string& prefix) {
        auto dump = [&](const std::vector<float>& v, const std::string& suffix) {
            const std::string path = prefix + suffix;
            FILE* f = fopen(path.c_str(), "wb");
            if (!f) {
                log_error("cannot write %s", path.c_str());
                return;
            }
            fwrite(v.data(), sizeof(float), v.size(), f);
            fclose(f);
            log_info("wrote %s (%zu floats)", path.c_str(), v.size());
        };
        if (model->meta.architecture == "moge2" ||
            model->meta.architecture == "moge3") {
            // monocular family (MoGe-2 / MoGe-3): NO pose. .local_points.bin is
            // the camera-frame METRIC point map (force_projection: rebuilt from
            // depth + intrinsics), .depth.bin the camera-z, .mask.bin the binary
            // validity (sigmoid > 0.5, plus the depth>0 gate on moge3),
            // .intrinsics.bin the NORMALIZED 3x3 (fx/fy relative to W/H,
            // cx = cy = 0.5) recovered host-side, .scale.bin the metric factor
            // exp(scale head), and .normal.bin the L2-normalized normal map
            // (moge-3 only -- moge-2-vitl has no normal head).
            dump(o.local_points, ".local_points.bin");
            dump(o.depth, ".depth.bin");
            dump(o.mask, ".mask.bin");
            dump(o.intrinsics, ".intrinsics.bin");
            if (!o.metric_scales.empty()) {
                dump(o.metric_scales, ".scale.bin");
            } else if (o.metric_scale > 0.0f) {
                std::vector<float> sc{o.metric_scale};
                dump(sc, ".scale.bin");
            }
            if (!o.normal.empty()) dump(o.normal, ".normal.bin");
            // Official infer(return_per_step=True): initial + each refinement
            // step's points/depth/intrinsics (MoGe-3, `--return-per-step`).
            if (o.point_steps > 0) {
                const int oh = o.out_h > 0 ? o.out_h : H;
                const int ow = o.out_w > 0 ? o.out_w : W;
                const size_t np = (size_t)S * oh * ow;
                auto slice_n = [](const std::vector<float>& v, size_t lo,
                                  size_t n) {
                    std::vector<float> s;
                    if (v.size() < lo + n) return s;
                    s.assign(v.begin() + lo, v.begin() + lo + n);
                    return s;
                };
                for (int k = 0; k < o.point_steps; k++) {
                    const std::string tag = std::to_string(k);
                    auto p = slice_n(o.points_per_step, (size_t)k * np * 3,
                                     np * 3);
                    auto d = slice_n(o.depth_per_step, (size_t)k * np, np);
                    auto q = slice_n(o.intrinsics_per_step,
                                     (size_t)k * 9 * S, 9 * S);
                    if (!p.empty()) dump(p, ".points_per_step" + tag + ".bin");
                    if (!d.empty()) dump(d, ".depth_per_step" + tag + ".bin");
                    if (!q.empty())
                        dump(q, ".intrinsics_per_step" + tag + ".bin");
                }
            }
            // MoGe-3 refiner (Stage B): per-step logz in / residual / refined
            // at the POINTS-HEAD resolution, which is where the refiner lives
            // (592x592 on the 518x518 gate frame, not the 518x518 output).
            // The gate's refiner-only rows read exactly these names; with
            // refiner_steps == 0 nothing is written, so the Stage-A contract
            // is byte-identical.
            if (o.refiner_steps > 0 && o.refiner_h > 0 && o.refiner_w > 0) {
                const size_t per = (size_t)S * o.refiner_h * o.refiner_w;
                auto slice = [&](const std::vector<float>& v, int k) {
                    std::vector<float> s;
                    const size_t lo = (size_t)k * per;
                    if (v.size() < lo + per) return s;
                    s.assign(v.begin() + lo, v.begin() + lo + per);
                    return s;
                };
                for (int k = 0; k < o.refiner_steps; k++) {
                    const std::string tag = std::to_string(k + 1);
                    auto in = slice(o.refiner_logz_in, k);
                    auto res = slice(o.refiner_out_logz, k);
                    auto ref = slice(o.refiner_logz_refined, k);
                    if (!in.empty()) dump(in, ".logz_in_step" + tag + ".bin");
                    if (!res.empty()) dump(res, ".out_logz_step" + tag + ".bin");
                    if (!ref.empty()) dump(ref, ".logz_refined_step" + tag + ".bin");
                }
            }
        } else if (model->meta.architecture == "dust3r") {
            // pair-wise family (M5): the model has NO pose head (dust3r's
            // poses come from the out-of-network global-alignment optimizer,
            // not ported). Both pointmaps live in view1's frame: s0 = head1
            // pts3d_in_self_view, s1 = head2 pts3d_in_other_view; conf is
            // 1+exp; depth is the pts3d camera-frame z.
            dump(o.local_points, ".local_points.bin");
            dump(o.conf, ".conf.bin");
            dump(o.depth, ".depth.bin");
            dump(o.world_points, ".points.bin");
        } else if (o.camera_poses.empty()) {
            // vggt family contract: pose_enc(S,9) + dedicated depth head.
            // vggt-1b additionally fills world_points/world_points_conf (the
            // official point head, view0-frame world pointmap); vggt-omega has
            // no point head so the conditional dumps are skipped there.
            dump(o.pose_enc, ".pose.bin");
            dump(o.depth, ".depth.bin");
            dump(o.depth_conf, ".depth_conf.bin");
            if (!o.text_embedding.empty())
                dump(o.text_embedding, ".text_embedding.bin");
            if (!o.world_points.empty()) {
                dump(o.world_points, ".points.bin");
                dump(o.world_points_conf, ".points_conf.bin");
            }
        } else {
            // pi3/mapanything family: pose.bin is the camera-to-world 4x4 stack.
            // These models have no dedicated depth head; the official convention
            // (and every eval here) uses the camera-frame z of the local points,
            // so emit .depth.bin too for a uniform cross-family output contract.
            dump(o.camera_poses, ".pose.bin");
            dump(o.pose_raw, ".pose_raw.bin");
            dump(o.local_points, ".local_points.bin");
            if (o.depth.empty() && !o.local_points.empty()) {
                const size_t n = o.local_points.size() / 3;
                o.depth.resize(n);
                for (size_t i = 0; i < n; i++)
                    o.depth[i] = o.local_points[3 * i + 2];
            }
            dump(o.depth, ".depth.bin");
            dump(o.conf, ".conf.bin");
            dump(o.world_points, ".points.bin");
            if (!o.mask.empty()) dump(o.mask, ".mask.bin");
            // Official multimodal output contract extras (mapanything / pi3x)
            if (!o.ray_directions.empty())
                dump(o.ray_directions, ".ray_directions.bin");
            if (!o.depth_along_ray.empty())
                dump(o.depth_along_ray, ".depth_along_ray.bin");
            if (!o.depth_z.empty()) dump(o.depth_z, ".depth_z.bin");
            if (!o.intrinsics.empty()) dump(o.intrinsics, ".intrinsics.bin");
            if (!o.non_ambiguous_mask.empty())
                dump(o.non_ambiguous_mask, ".non_ambiguous_mask.bin");
            if (!o.non_ambiguous_mask_logits.empty())
                dump(o.non_ambiguous_mask_logits,
                     ".non_ambiguous_mask_logits.bin");
            if (o.metric_scale > 0.0f) {
                std::vector<float> sc{o.metric_scale};
                dump(sc, ".scale.bin");
            }
            // pi4 tracking (--tracking): motion-decoder patch tokens {C, P, S}
            // ne0-fast (flat addr = c + C*(p + P*s)); the tracker/motion-mask
            // graphs consume them in later phase-2 steps.
            if (!o.motion_tokens.empty()) dump(o.motion_tokens, ".motion.bin");
            // pi4 tracking head (--tracking): tracks {S,H,W,2} full-res pixel
            // coords relative to the query frame; visibility / track_conf
            // {S,H,W} sigmoid probabilities (official prediction convention).
            if (!o.tracks.empty()) {
                dump(o.tracks, ".tracks.bin");
                dump(o.visibility, ".visibility.bin");
                dump(o.track_conf, ".track_conf.bin");
            }
            // pi4 motion mask + lifted tracks (--tracking): dynamic_mask
            // {S,H,W} sigmoid; tracks_3d {S,H,W,3} metric world points at the
            // track coords, NaN outside the frame (official lift_tracks).
            if (!o.dynamic_mask.empty()) {
                dump(o.dynamic_mask, ".dynamic_mask.bin");
                dump(o.tracks_3d, ".tracks_3d.bin");
            }
        }
    };

    // --bin-list: many frame files at ONE shape, one process (the graph is
    // built once). Each line is "<frames.bin> <out_prefix>". This is what the
    // official-eval baseline uses so a benchmark's hundreds of images do not
    // each pay the ~1.3 GB GGUF load + graph build.
    if (!bin_list.empty()) {
        if (S <= 0 || H <= 0 || W <= 0) {
            log_error("--bin-list requires explicit --S/--H/--W");
            return 1;
        }
        const size_t want = (size_t)S * 3 * H * W;
        std::ifstream lf(bin_list);
        if (!lf) {
            log_error("cannot open --bin-list %s", bin_list.c_str());
            return 1;
        }
        std::string line;
        int done = 0;
        while (std::getline(lf, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::string fpath, prefix;
            PriorPaths pp;
            if (!split_prior_line(line, fpath, prefix, pp)) return 1;
            const bool has_fov = pp.fov_x_deg != 0.0f;
            if (has_fov && !fov_arch) {
                log_error("fov_x is only supported by moge2/moge3 (got '%s')",
                          model->meta.architecture.c_str());
                return 1;
            }
            const bool has_mo = moge_opts_any(pp.moge);
            if (has_mo && !fov_arch) {
                log_error("MoGe infer flags are only supported by moge2/moge3");
                return 1;
            }
            const unsigned bits = pp.bits();
            if (!ensure_runtime(bits, pp.moge.use_fp16)) return 1;
            std::ifstream ff(fpath, std::ios::binary);
            if (!ff) {
                log_error("cannot open %s", fpath.c_str());
                return 1;
            }
            frames.data.resize(want);
            ff.read(reinterpret_cast<char*>(frames.data.data()),
                    (std::streamsize)(want * sizeof(float)));
            if ((size_t)ff.gcount() != want * sizeof(float)) {
                log_error("%s: expected %zu f32, got %zu", fpath.c_str(), want,
                          (size_t)ff.gcount() / sizeof(float));
                return 1;
            }
            PriorData pd;
            GeometricInputs geom;
            if ((bits != 0 || has_fov || has_mo) &&
                !load_prior_files(pp, S, H, W, pd, geom)) return 1;
            if (!rt->run(frames.data.data(),
                         (bits != 0 || has_fov || has_mo) ? &geom : nullptr,
                         out))
                return 1;
            write_outputs(out, prefix);
            done++;
        }
        log_info("batch done: %d frame file(s)", done);
        return 0;
    }

    // --serve: the stdin-driven variant of --bin-list. Same one-shape,
    // one-process contract, but each entry is answered with a single "OK" /
    // "ERR ..." line on stdout so a driver can keep the 1.3 GB weights and the
    // built graph alive across a whole benchmark instead of paying the load
    // per sample. Requires explicit --S/--H/--W.
    if (serve) {
        if (S <= 0 || H <= 0 || W <= 0) {
            log_error("--serve requires explicit --S/--H/--W");
            return 1;
        }
        const size_t want = (size_t)S * 3 * H * W;
        frames.data.resize(want);
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::string fpath, prefix;
            PriorPaths pp;
            if (!split_prior_line(line, fpath, prefix, pp)) {
                printf("ERR bad line\n");
                fflush(stdout);
                continue;
            }
            const bool has_fov = pp.fov_x_deg != 0.0f;
            if (has_fov && !fov_arch) {
                printf("ERR fov_x unsupported for this architecture\n");
                fflush(stdout);
                continue;
            }
            const bool has_mo = moge_opts_any(pp.moge);
            if (has_mo && !fov_arch) {
                printf("ERR MoGe infer flags unsupported for this architecture\n");
                fflush(stdout);
                continue;
            }
            const unsigned bits = pp.bits();
            if (!ensure_runtime(bits, pp.moge.use_fp16)) {
                printf("ERR runtime build failed\n");
                fflush(stdout);
                continue;
            }
            std::ifstream ff(fpath, std::ios::binary);
            if (!ff) {
                printf("ERR cannot open %s\n", fpath.c_str());
                fflush(stdout);
                continue;
            }
            ff.read(reinterpret_cast<char*>(frames.data.data()),
                    (std::streamsize)(want * sizeof(float)));
            if ((size_t)ff.gcount() != want * sizeof(float)) {
                printf("ERR %s expected %zu f32\n", fpath.c_str(), want);
                fflush(stdout);
                continue;
            }
            PriorData pd;
            GeometricInputs geom;
            if ((bits != 0 || has_fov || has_mo) &&
                !load_prior_files(pp, S, H, W, pd, geom)) {
                printf("ERR prior load failed\n");
                fflush(stdout);
                continue;
            }
            if (!rt->run(frames.data.data(),
                         (bits != 0 || has_fov || has_mo) ? &geom : nullptr,
                         out)) {
                printf("ERR run failed\n");
                fflush(stdout);
                continue;
            }
            write_outputs(out, prefix);
            printf("OK\n");
            fflush(stdout);
        }
        return 0;
    }

    // Single-shot path: load the optional prior files once, build the
    // matching graph, then run.
    PriorData single_pd;
    GeometricInputs single_geom;
    const unsigned single_bits = prior_paths.bits();
    const bool single_has_fov = prior_paths.fov_x_deg != 0.0f;
    const bool single_has_mo = moge_opts_any(prior_paths.moge);
    if (!ensure_runtime(single_bits, prior_paths.moge.use_fp16)) return 1;
    if ((single_bits != 0 || single_has_fov || single_has_mo) &&
        !load_prior_files(prior_paths, S, H, W, single_pd, single_geom))
        return 1;
    auto run_once = [&]() {
        return rt->run(
            frames.data.data(),
            (single_bits != 0 || single_has_fov || single_has_mo)
                ? &single_geom
                : nullptr,
            out);
    };

    // Warmup iterations let ggml's CUDA graph replay engage: the CUDA backend
    // only starts capturing after two consecutive computes with unchanged
    // graph properties, and a fresh process would otherwise never reach
    // steady state (single-shot runs pay ~60 ms of kernel-launch overhead).
    // Timed repeats then report per-iteration latency from this same process.
    for (int i = 0; i < warmup; i++) {
        if (!run_once()) return 1;
    }
    std::vector<double> iter_ms, iter_s1, iter_s2;
    for (int i = 0; i < repeats; i++) {
        if (!run_once()) return 1;
        iter_ms.push_back(out.timing_ms["inference_total"]);
        if (out.timing_ms.count("stage1_backbone"))
            iter_s1.push_back(out.timing_ms["stage1_backbone"]);
        if (out.timing_ms.count("stage23_agg_heads"))
            iter_s2.push_back(out.timing_ms["stage23_agg_heads"]);
    }
    const double t3 = steady_ms();

    write_outputs(out, out_prefix);

    const double t4 = steady_ms();

    // timing JSON: phase breakdown, mirrored to stderr (--timing) and the
    // meta.json sidecar so benchmark scripts can parse either. The last
    // run's per-phase values are kept for compatibility; aggregates over the
    // timed iterations describe steady-state latency.
    std::vector<std::string> tparts;
    auto tpush = [&tparts](const std::string& k, double v) {
        char buf[96];
        snprintf(buf, sizeof(buf), "\"%s\":%.2f", k.c_str(), v);
        tparts.push_back(buf);
    };
    auto tpush_raw = [&tparts](const std::string& k, const std::string& v) {
        tparts.push_back("\"" + k + "\":" + v);
    };
    auto med = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v.empty() ? 0.0 : v[v.size() / 2 - (v.size() % 2 == 0 ? 1 : 0)];
    };
    auto pctl = [](std::vector<double> v, double p) {
        std::sort(v.begin(), v.end());
        return v.empty() ? 0.0
                         : v[std::min((size_t)(p * (v.size() - 1) + 0.5),
                                      v.size() - 1)];
    };
    tpush("load_model", t1 - t0);
    tpush("preprocess", t2 - t1);
    for (const auto& [k, v] : out.timing_ms) tpush(k, v);
    tpush("write_outputs", t4 - t3);
    tpush("end_to_end", t4 - t0);
    if (repeats > 1 || warmup > 0) {
        tpush("warmup", warmup);
        tpush("repeats", repeats);
        tpush("inference_p50", med(iter_ms));
        tpush("inference_p95", pctl(iter_ms, 0.95));
        tpush("inference_mean", std::accumulate(iter_ms.begin(),
                                                iter_ms.end(), 0.0) /
                                   std::max(1, (int)iter_ms.size()));
        if (!iter_s1.empty()) tpush("stage1_p50", med(iter_s1));
        if (!iter_s2.empty()) tpush("stage2_p50", med(iter_s2));
        std::string arr = "[";
        for (size_t i = 0; i < iter_ms.size(); i++) {
            if (i) arr += ",";
            char buf[32];
            snprintf(buf, sizeof(buf), "%.2f", iter_ms[i]);
            arr += buf;
        }
        tpush_raw("iterations_ms", arr + "]");
    }
    std::string tj;
    for (size_t i = 0; i < tparts.size(); i++) {
        if (i) tj += ",";
        tj += tparts[i];
    }
    if (timing) {
        fprintf(stderr,
                "{\"backend\":\"%s\",\"S\":%d,\"H\":%d,\"W\":%d,"
                "\"image_size\":%d,\"resize_mode\":\"%s\",\"timing_ms\":{%s}}\n",
                be.name.c_str(), S, H, W, image_size, resize_mode.c_str(),
                tj.c_str());
    }

    const std::string meta_path = out_prefix + ".meta.json";
    FILE* f = fopen(meta_path.c_str(), "w");
    if (f) {
        // dense outputs may live at a patch-aligned resolution that differs
        // from the input (original-VGGT at non-multiple sizes); report the
        // actual geometry when the runtime provides it
        const int oH = out.out_h > 0 ? out.out_h : H;
        const int oW = out.out_w > 0 ? out.out_w : W;
        const bool is_pi3 = !out.camera_poses.empty();
        const char* pose_layout =
            (model->meta.architecture == "dust3r" ||
             model->meta.architecture == "moge2" ||
             model->meta.architecture == "moge3")
                ? "none"
                : (is_pi3 ? "S,16" : "S,9");
        fprintf(f,
                "{\"backend\":\"%s\",\"model\":\"%s\",\"S\":%d,\"H\":%d,"
                "\"W\":%d,\"image_size\":%d,\"refine_steps\":%d,"
                "\"point_steps\":%d,"
                "\"layout\":{\"pose\":\"%s\",\"depth\":\"S,%d,%d\","
                "\"pts\":\"S,%d,%d,3\"},\"timing_ms\":{%s}}\n",
                be.name.c_str(), model_path.c_str(), S, H, W, image_size,
                out.refiner_steps, out.point_steps, pose_layout, oH, oW, oH, oW,
                tj.c_str());
        fclose(f);
    }
    return 0;
}
