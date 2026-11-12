// Factory of the Real-ESRGAN image runner (HIP target; image_runner.cpp).
// Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_REALESRGAN_IMAGE_RUNNER_HPP_
#define GUFO_MODELS_REALESRGAN_IMAGE_RUNNER_HPP_

#include <memory>
#include <string>

#include <gufo/ext/image.hpp>

namespace gufo::models::realesrgan {

/// Loads the safetensors file `options.model_root` and wraps the HIP
/// upscaler as an ext::ImageRunner (ext::ImageRunnerOptionsFactory).
std::unique_ptr<ext::ImageRunner> CreateRealesrganRunner(
    const ext::ImageRunnerOptions& options, std::string* error);

}  // namespace gufo::models::realesrgan

#endif  // GUFO_MODELS_REALESRGAN_IMAGE_RUNNER_HPP_
