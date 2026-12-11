// Request mapping for the Real-ESRGAN frame_postprocess provider (request_mapping.hpp).
// Written with AI assistance (Claude Code).
#include "request_mapping.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>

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

std::vector<int> UpscaleFactors(const RunnerSettings& settings) {
  if (settings.scale >= 4)
    return {2, 4};
  return {2};
}

ext::experimental::FramePostprocessCapabilities FrameCapabilities(
    const RunnerSettings& settings) {
  ext::experimental::FramePostprocessCapabilities capabilities;
  capabilities.upscale_factors = UpscaleFactors(settings);
  capabilities.interpolate = false;
  capabilities.max_interpolation_times = 0;
  capabilities.max_input_width = kMaxOutputSide / 2;
  capabilities.max_input_height = kMaxOutputSide / 2;
  return capabilities;
}

bool CheckUpscaleCall(const ext::ImageBuffer& input, int factor,
                      const RunnerSettings& settings, std::string* error) {
  const auto fail = [error](std::string message) {
    if (error != nullptr)
      *error = std::move(message);
    return false;
  };
  const auto factors = UpscaleFactors(settings);
  if (std::find(factors.begin(), factors.end(), factor) == factors.end())
    return fail("Real-ESRGAN upscales by " +
                std::string(factors.size() == 2 ? "2 or 4" : "2") +
                ", not " + std::to_string(factor) + "; see " + kOptionScale);
  if (input.width < 1 || input.height < 1)
    return fail("the input frame is empty");
  const std::size_t pixels = static_cast<std::size_t>(input.width) *
                             static_cast<std::size_t>(input.height);
  if (input.rgba.size() < pixels * 4)
    return fail("the input frame buffer is short");
  if (static_cast<std::int64_t>(input.width) * factor > kMaxOutputSide ||
      static_cast<std::int64_t>(input.height) * factor > kMaxOutputSide)
    return fail("output is limited to " + std::to_string(kMaxOutputSide) +
                "x" + std::to_string(kMaxOutputSide) + " (input " +
                std::to_string(input.width) + "x" +
                std::to_string(input.height) + " x" + std::to_string(factor) +
                ")");
  return true;
}

std::string ModelIdFromPath(std::string_view model_root) {
  const std::filesystem::path path(
      std::u8string(model_root.begin(), model_root.end()));
  const auto stem = path.stem().u8string();
  if (stem.empty())
    return "realesrgan";
  return std::string(stem.begin(), stem.end());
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
