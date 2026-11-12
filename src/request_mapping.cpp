// Request mapping for the Real-ESRGAN image provider (request_mapping.hpp).
// Written with AI assistance (Claude Code).
#include "request_mapping.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace gufo::models::realesrgan {

bool ParseRunnerSettings(const ext::ParsedOptions& options,
                         RunnerSettings* settings, std::string* error) {
  RunnerSettings parsed;
  try {
    if (const auto* scale =
            ext::FindOption<std::int64_t>(options, kOptionScale)) {
      if (*scale != 2 && *scale != 4) {
        if (error != nullptr)
          *error = std::string(kOptionScale) + " must be 2 or 4";
        return false;
      }
      parsed.scale = static_cast<int>(*scale);
    }
    if (const auto* tile =
            ext::FindOption<std::int64_t>(options, kOptionTilePixels)) {
      if (*tile < 1 || static_cast<std::uint64_t>(*tile) > kMaxTilePixels) {
        if (error != nullptr)
          *error = std::string(kOptionTilePixels) + " must be between 1 and " +
                   std::to_string(kMaxTilePixels);
        return false;
      }
      parsed.tile_pixels = static_cast<std::size_t>(*tile);
    }
    if (const auto* fp32 = ext::FindOption<bool>(options, kOptionFp32))
      parsed.fp32 = *fp32;
  } catch (const std::exception& e) {
    if (error != nullptr)
      *error = std::string("invalid provider option: ") + e.what();
    return false;
  }
  *settings = parsed;
  return true;
}

void ValidateUpscaleRequest(const ext::ImageRequest& request,
                            const RunnerSettings& settings) {
  if (request.images.size() != 1)
    throw std::invalid_argument(
        "Real-ESRGAN upscaling takes exactly one reference image");
  if (!request.loras.empty())
    throw std::invalid_argument(
        "Real-ESRGAN upscaling does not apply LoRA adapters");
  if (request.width < 1 || request.height < 1 ||
      request.width > kMaxOutputSide || request.height > kMaxOutputSide)
    throw std::invalid_argument("output is limited to " +
                                std::to_string(kMaxOutputSide) + "x" +
                                std::to_string(kMaxOutputSide));
  const auto& in = request.images.front();
  if (in.width < 1 || in.height < 1)
    throw std::invalid_argument("reference image is empty");
  const std::int64_t max_w =
      static_cast<std::int64_t>(in.width) * settings.scale;
  const std::int64_t max_h =
      static_cast<std::int64_t>(in.height) * settings.scale;
  if (request.width > max_w || request.height > max_h)
    throw std::invalid_argument(
        "output " + std::to_string(request.width) + "x" +
        std::to_string(request.height) + " exceeds " +
        std::to_string(settings.scale) + "x the reference image (" +
        std::to_string(in.width) + "x" + std::to_string(in.height) +
        "); see " + kOptionScale);
}

std::vector<std::uint8_t> Rgb24FromRgba(const ext::ImageBuffer& image) {
  const std::size_t pixels = static_cast<std::size_t>(image.width) *
                             static_cast<std::size_t>(image.height);
  if (image.rgba.size() < pixels * 4)
    throw std::invalid_argument("reference image buffer is short");
  std::vector<std::uint8_t> rgb(pixels * 3);
  for (std::size_t i = 0; i < pixels; ++i) {
    rgb[i * 3] = image.rgba[i * 4];
    rgb[i * 3 + 1] = image.rgba[i * 4 + 1];
    rgb[i * 3 + 2] = image.rgba[i * 4 + 2];
  }
  return rgb;
}

ext::ImageBuffer RgbaFromRgb24(int width, int height,
                               const std::uint8_t* rgb24) {
  ext::ImageBuffer out;
  out.width = width;
  out.height = height;
  const std::size_t pixels =
      static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
  out.rgba.resize(pixels * 4);
  for (std::size_t i = 0; i < pixels; ++i) {
    out.rgba[i * 4] = rgb24[i * 3];
    out.rgba[i * 4 + 1] = rgb24[i * 3 + 1];
    out.rgba[i * 4 + 2] = rgb24[i * 3 + 2];
    out.rgba[i * 4 + 3] = 255;
  }
  return out;
}

}  // namespace gufo::models::realesrgan
