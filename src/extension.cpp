// Extension entry: registers the GPU-free probe of the Real-ESRGAN provider
// so every build recognises its files. The HIP target (provider.cpp)
// re-registers the ID with the runner factory; without it the host reports
// "cannot run in this build".
// Written with AI assistance (Claude Code).
#include <gufo/ext/image.hpp>
#include <gufo/ext/registry.hpp>

#include "probe.hpp"

void realesrgan_register(gufo::ext::Registry& registry) {
  using namespace gufo::models::realesrgan;
  registry.AddImageProvider({
      .id = "realesrgan",
      .probe = &ProbeRealesrgan,
      .resolve = &ResolveRealesrganArtifacts,
      .create = nullptr,
  });
}
