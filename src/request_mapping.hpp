// Host-side glue between the Gufo image capability (gufo/ext/image.hpp) and
// the Real-ESRGAN upscaler: start-up options, request validation and the
// RGBA <-> RGB24 conversion. No HIP, so the CPU build compiles and tests it.
//
// Contract (capability image_generation, edits only):
//   ImageRequest::images[0]  the picture to upscale (exactly one)
//   width x height           the output; the x4 network output is fitted
//                            with a centre crop (Fit::kCrop), as the former
//                            /v1/images/upscale endpoint did by default
//   --upscale-scale          largest magnification the provider accepts per
//                            axis (4 = native, 2); the host always sends a
//                            size, so a request beyond it is rejected rather
//                            than silently resampled
// Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_REALESRGAN_REQUEST_MAPPING_HPP_
#define GUFO_MODELS_REALESRGAN_REQUEST_MAPPING_HPP_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <gufo/ext/image.hpp>
#include <gufo/ext/options.hpp>

namespace gufo::models::realesrgan {

inline constexpr int kDefaultScale = 4;
inline constexpr int kMaxOutputSide = 8192;
inline constexpr std::size_t kMaxTilePixels = std::size_t{1} << 26;

inline constexpr const char* kOptionScale = "--upscale-scale";
inline constexpr const char* kOptionTilePixels = "--upscale-tile-pixels";
inline constexpr const char* kOptionFp32 = "--upscale-fp32";

struct RunnerSettings {
  int scale{kDefaultScale};    // 2 or 4
  std::size_t tile_pixels{0};  // 0 = the upscaler's default (512 Ki)
  bool fp32{false};            // direct FP32 convolutions
};

/// Reads the `--upscale-*` options the host parsed for this provider. Absent
/// options keep their defaults; an out-of-range value sets `error`.
[[nodiscard]] bool ParseRunnerSettings(const ext::ParsedOptions& options,
                                       RunnerSettings* settings,
                                       std::string* error);

/// Rejects what the upscaler cannot serve (std::invalid_argument -> HTTP
/// 400): not exactly one reference image, LoRA adapters, an output side
/// above kMaxOutputSide, or a magnification above settings.scale on either
/// axis.
void ValidateUpscaleRequest(const ext::ImageRequest& request,
                            const RunnerSettings& settings);

/// Packed RGB24 [h, w, 3] of an RGBA buffer; the alpha channel is dropped
/// (the network takes opaque RGB).
[[nodiscard]] std::vector<std::uint8_t> Rgb24FromRgba(
    const ext::ImageBuffer& image);

/// Opaque RGBA buffer of a packed RGB24 [height, width, 3] picture.
[[nodiscard]] ext::ImageBuffer RgbaFromRgb24(int width, int height,
                                             const std::uint8_t* rgb24);

}  // namespace gufo::models::realesrgan

#endif  // GUFO_MODELS_REALESRGAN_REQUEST_MAPPING_HPP_
