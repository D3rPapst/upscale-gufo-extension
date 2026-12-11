// Factory of the Real-ESRGAN frame_postprocess runner (HIP target;
// frame_runner.cpp).
// Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_REALESRGAN_FRAME_RUNNER_HPP_
#define GUFO_MODELS_REALESRGAN_FRAME_RUNNER_HPP_

#include <memory>
#include <string>

#include <gufo/ext/experimental/frame_postprocess.hpp>

namespace gufo::models::realesrgan {

/// Loads the safetensors file `options.model_root` and wraps the HIP
/// upscaler as an ext::experimental::FramePostprocessRunner
/// (FramePostprocessRunnerFactory).
std::unique_ptr<ext::experimental::FramePostprocessRunner>
CreateRealesrganFrameRunner(
    const ext::experimental::FramePostprocessRunnerOptions& options,
    std::string* error);

}  // namespace gufo::models::realesrgan

#endif  // GUFO_MODELS_REALESRGAN_FRAME_RUNNER_HPP_
