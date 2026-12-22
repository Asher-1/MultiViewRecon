// Image loading for mapggml (convenience path).
//
// PARITY NOTE: the bit-exact input path is the raw f32 --bin feed produced by
// the official Python loader (PIL bicubic). stb's Catmull-Rom resampler is
// close to but not identical to PIL's BICUBIC; use --bin for parity runs and
// --images only for smoke tests.
#pragma once

#include "mapggml/capi.h"

#include <string>
#include <vector>

namespace mapggml {

// Official load_and_preprocess_images equivalent (mode = "balanced" or
// "max_size"):
//   balanced: extreme aspect ratios center-cropped into [0.5, 2.0],
//     patch-multiple target shape around (image_resolution/patch_size)^2
//     tokens; mixed sizes white-padded to a common size.
//   max_size: longest side = image_resolution, other side rounded to a
//     patch multiple; mixed sizes white-padded to a common size.
// Bicubic resize; returns (S, 3, H, W) floats in [0, 1] plus the common
// H, W.
bool load_images_official(const std::vector<std::string>& paths,
                          int image_resolution, int patch_size,
                          std::vector<float>& out, int& height, int& width,
                          const std::string& mode = "balanced");

// In-memory variant with the same official preprocessing: views are
// borrowed for the duration of the call; RGB8/RGBA8/GRAY8/BGR8/BGRA8 are
// converted to RGB internally and row_stride_bytes is honored. Feeds the
// host-application (ACloudViewer AICore) integration path.
bool load_images_official_views(const mapggml_image_view* views, int n,
                                int image_resolution, int patch_size,
                                std::vector<float>& out, int& height,
                                int& width, const std::string& mode);

// Raw image decode without any resize: RGB8 -> [0,1] f32 frames in the same
// (S,3,H,W) channel-plane layout as the preprocessing path. All inputs must
// share one (H,W) for the official batched infer() protocol (MoGe-2/3).
bool load_images_raw(const std::vector<std::string>& paths,
                     std::vector<float>& out, int& height, int& width);
bool load_images_raw_views(const mapggml_image_view* views, int n,
                           std::vector<float>& out, int& height, int& width);

// Official MoGe infer() grid helper: num_tokens = num_tokens_override if
// > 0 else int(min + (resolution_level / 9) * (max - min)), then
//   base_h = round(sqrt(num_tokens / aspect_ratio)),
//   base_w = round(sqrt(num_tokens * aspect_ratio))  (Python round-half-even)
// and encoder grid (base_h * patch_size, base_w * patch_size).
bool moge_official_grid(int height, int width, int patch_size,
                        const int tokens_range[2], int resolution_level,
                        int num_tokens_override, int& enc_h, int& enc_w,
                        int& num_tokens);

}  // namespace mapggml
