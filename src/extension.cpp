// Extension entry: registers the GPU-free probe of the Real-ESRGAN
// frame_postprocess provider so every build recognises its files. The HIP
// target (provider.cpp) re-registers the ID with the runner factory; without
// it the host reports "cannot run in this build".
// Written with AI assistance (Claude Code).
#include <gufo/ext/experimental/frame_postprocess.hpp>
#include <gufo/ext/registry.hpp>

#include "probe.hpp"

void upscale_register(gufo::ext::Registry& registry) {
  (void)registry;
  using namespace gufo::models::realesrgan;
  gufo::ext::experimental::RegisterFramePostprocessProvider({
      .id = "realesrgan",
      .probe = &ProbeRealesrgan,
      .resolve = &ResolveRealesrganArtifacts,
      .create = nullptr,
  });
}
