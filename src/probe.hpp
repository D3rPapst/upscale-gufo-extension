// GPU-free probe of a converted Real-ESRGAN SRVGGNetCompact safetensors file
// (srvgg_weights.hpp): the header must describe the architecture, so a
// file of another provider with a similar name is never claimed.
// Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_REALESRGAN_PROBE_HPP_
#define GUFO_MODELS_REALESRGAN_PROBE_HPP_

#include <string>
#include <string_view>

namespace gufo::models::realesrgan {

/// True when `model_root` is a safetensors file whose header describes an
/// SRVGGNetCompact (FramePostprocessProbe).
[[nodiscard]] bool ProbeRealesrgan(std::string_view model_root);

/// The same check with a reason (FramePostprocessArtifactResolver).
[[nodiscard]] bool ResolveRealesrganArtifacts(std::string_view model_root,
                                              std::string* error);

}  // namespace gufo::models::realesrgan

#endif  // GUFO_MODELS_REALESRGAN_PROBE_HPP_
