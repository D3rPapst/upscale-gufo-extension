// ext::ImageRunner over the HIP Real-ESRGAN upscaler (image_runner.hpp).
// Written with AI assistance (Claude Code).
#include "image_runner.hpp"

#include <chrono>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "request_mapping.hpp"
#include "upscaler.hpp"

namespace gufo::models::realesrgan {
namespace {

class RealesrganImageRunner final : public ext::ImageRunner {
public:
  RealesrganImageRunner(std::unique_ptr<Upscaler> upscaler,
                        RunnerSettings settings)
      : upscaler_(std::move(upscaler)), settings_(settings) {}

  ext::ImageResult Generate(
      const ext::ImageRequest& request,
      const ext::CancellationCheck& is_cancelled) override {
    // The host validates before Generate; keep the guard for direct callers.
    ValidateUpscaleRequest(request, settings_);
    if (is_cancelled && is_cancelled())
      throw std::runtime_error("image request cancelled");
    const auto started = std::chrono::steady_clock::now();
    const auto& in = request.images.front();
    const std::vector<std::uint8_t> rgb24 = Rgb24FromRgba(in);
    std::vector<std::uint8_t> out24(
        static_cast<std::size_t>(request.width) *
        static_cast<std::size_t>(request.height) * 3);
    std::string error;
    // One network pass; cancellation is polled before and after it (the
    // upscaler has no hook inside a frame).
    if (!upscaler_->Upscale(rgb24.data(), in.width, in.height, request.width,
                            request.height, Fit::kCrop, out24.data(), &error))
      throw std::runtime_error("Real-ESRGAN upscale failed: " + error);
    if (is_cancelled && is_cancelled())
      throw std::runtime_error("image request cancelled");
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - started)
                          .count();
    ext::ImageResult result;
    result.image = RgbaFromRgb24(request.width, request.height, out24.data());
    result.metrics.denoise_ms = ms;
    result.metrics.total_ms = ms;
    result.metrics.resident_weight_bytes = upscaler_->weight_bytes();
    result.metrics.steps = 1;
    return result;
  }

  std::optional<ext::ImageCapabilities> Capabilities() const override {
    return ext::ImageCapabilities{.edits = true,
                                  .transparent_background = false};
  }

  void ValidateRequest(const ext::ImageRequest& request) const override {
    ValidateUpscaleRequest(request, settings_);
  }

private:
  std::unique_ptr<Upscaler> upscaler_;
  RunnerSettings settings_;
};

}  // namespace

std::unique_ptr<ext::ImageRunner> CreateRealesrganRunner(
    const ext::ImageRunnerOptions& options, std::string* error) {
  RunnerSettings settings;
  if (!ParseRunnerSettings(options.options, &settings, error))
    return nullptr;
  std::unique_ptr<Upscaler> upscaler = Upscaler::Load(
      options.model_root, settings.fp32 ? Precision::kFp32 : Precision::kFp16,
      error);
  if (upscaler == nullptr)
    return nullptr;
  if (settings.tile_pixels != 0)
    upscaler->SetTilePixels(settings.tile_pixels);
  return std::make_unique<RealesrganImageRunner>(std::move(upscaler),
                                                 settings);
}

}  // namespace gufo::models::realesrgan
