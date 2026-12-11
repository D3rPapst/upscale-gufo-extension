// Host-side glue between Gufo's experimental frame_postprocess capability
// (gufo/ext/experimental/frame_postprocess.hpp) and the Real-ESRGAN upscaler:
// start-up options, the declared capabilities, the per-call checks and the
// RGBA <-> RGB24 conversion. No HIP, so the CPU build compiles and tests it.
//
// Contract (capability frame_postprocess, upscaling only):
//   Upscale(input, factor)   one frame; the output is exactly factor x input
//                            on each axis (the core checks this)
//   upscale_factors          {2, 4} with --upscale-scale 4 (default), {2}
//                            with --upscale-scale 2; the x4 network output is
//                            resized to x2 with the antialiased Lanczos-3
//                            filter, as the former image provider did
//   max_input_width/height   kMaxOutputSide / 2 (4096); a x4 call above
//                            kMaxOutputSide / 4 per side is refused
// The core owns decoding, PNG encoding, video frames and the audio track
// (POST /v1/images/upscale, POST /v1/videos/upscale).
// Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_REALESRGAN_REQUEST_MAPPING_HPP_
#define GUFO_MODELS_REALESRGAN_REQUEST_MAPPING_HPP_

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <gufo/ext/experimental/frame_postprocess.hpp>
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

/// Integer factors Upscale produces with these settings: {2, 4} or {2}.
[[nodiscard]] std::vector<int> UpscaleFactors(const RunnerSettings& settings);

/// What the runner declares to the core (no interpolation, no request
/// options).
[[nodiscard]] ext::experimental::FramePostprocessCapabilities
FrameCapabilities(const RunnerSettings& settings);

/// Checks one Upscale call: a declared factor, a non-empty input whose buffer
/// holds width * height RGBA pixels, and an output of at most kMaxOutputSide
/// per side. False with `error` set otherwise.
[[nodiscard]] bool CheckUpscaleCall(const ext::ImageBuffer& input, int factor,
                                    const RunnerSettings& settings,
                                    std::string* error);

/// Public model ID: the weight file's stem (realesr-general-x4v3 for
/// .../realesr-general-x4v3.safetensors), "realesrgan" when there is none.
[[nodiscard]] std::string ModelIdFromPath(std::string_view model_root);

/// Packed RGB24 [h, w, 3] of an RGBA buffer; the alpha channel is dropped
/// (the network takes opaque RGB).
[[nodiscard]] std::vector<std::uint8_t> Rgb24FromRgba(
    const ext::ImageBuffer& image);

/// Opaque RGBA buffer of a packed RGB24 [height, width, 3] picture.
[[nodiscard]] ext::ImageBuffer RgbaFromRgb24(int width, int height,
                                             const std::uint8_t* rgb24);

}  // namespace gufo::models::realesrgan

#endif  // GUFO_MODELS_REALESRGAN_REQUEST_MAPPING_HPP_
