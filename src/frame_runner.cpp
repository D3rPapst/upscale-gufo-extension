// ext::experimental::FramePostprocessRunner over the HIP Real-ESRGAN
// upscaler (frame_runner.hpp). One Upscale call is one frame: an image of
// POST /v1/images/upscale, or one frame of POST /v1/videos/upscale.
// Written with AI assistance (Claude Code).
#include "frame_runner.hpp"

#include <cstdint>
#include <filesystem>
#include <utility>
#include <vector>

#include "request_mapping.hpp"
#include "upscaler.hpp"

namespace gufo::models::realesrgan {
namespace {

namespace experimental = ext::experimental;

class RealesrganFrameRunner final : public experimental::FramePostprocessRunner {
public:
  RealesrganFrameRunner(std::unique_ptr<Upscaler> upscaler,
                        RunnerSettings settings, std::string model_id)
      : upscaler_(std::move(upscaler)), settings_(settings),
        model_id_(std::move(model_id)) {}

  experimental::FramePostprocessCapabilities Capabilities() const override {
    return FrameCapabilities(settings_);
  }

  bool Upscale(const ext::ImageBuffer& input, int factor,
               const ext::ParsedOptions& options,
               const ext::CancellationCheck& is_cancelled,
               ext::ImageBuffer* output, std::string* error) override {
    (void)options;  // no per-request options are declared
    if (!CheckUpscaleCall(input, factor, settings_, error))
      return false;
    if (is_cancelled && is_cancelled()) {
      if (error != nullptr)
        *error = "the request was cancelled";
      return false;
    }
    const int out_w = input.width * factor;
    const int out_h = input.height * factor;
    const std::vector<std::uint8_t> rgb24 = Rgb24FromRgba(input);
    std::vector<std::uint8_t> out24(static_cast<std::size_t>(out_w) *
                                    static_cast<std::size_t>(out_h) * 3);
    std::string upscale_error;
    // One network pass per frame (tiled inside); the upscaler has no
    // cancellation hook within a frame, so the check runs before and after.
    // The output keeps the input's aspect ratio exactly, so the fit mode
    // does not crop anything.
    if (!upscaler_->Upscale(rgb24.data(), input.width, input.height, out_w,
                            out_h, Fit::kCrop, out24.data(), &upscale_error)) {
      if (error != nullptr)
        *error = "Real-ESRGAN upscale failed: " + upscale_error;
      return false;
    }
    if (is_cancelled && is_cancelled()) {
      if (error != nullptr)
        *error = "the request was cancelled";
      return false;
    }
    *output = RgbaFromRgb24(out_w, out_h, out24.data());
    return true;
  }

  std::string ModelId() const override { return model_id_; }

private:
  std::unique_ptr<Upscaler> upscaler_;
  RunnerSettings settings_;
  std::string model_id_;
};

}  // namespace

std::unique_ptr<experimental::FramePostprocessRunner>
CreateRealesrganFrameRunner(
    const experimental::FramePostprocessRunnerOptions& options,
    std::string* error) {
  RunnerSettings settings;
  if (!ParseRunnerSettings(options.options, &settings, error))
    return nullptr;
  const std::filesystem::path weights(
      std::u8string(options.model_root.begin(), options.model_root.end()));
  std::unique_ptr<Upscaler> upscaler = Upscaler::Load(
      weights, settings.fp32 ? Precision::kFp32 : Precision::kFp16, error);
  if (upscaler == nullptr)
    return nullptr;
  if (settings.tile_pixels != 0)
    upscaler->SetTilePixels(settings.tile_pixels);
  return std::make_unique<RealesrganFrameRunner>(
      std::move(upscaler), settings, ModelIdFromPath(options.model_root));
}

}  // namespace gufo::models::realesrgan
