// Real-ESRGAN image provider (capability image_generation, edits only): the
// HIP target's registration with the runner factory. The extension entry
// (extension.cpp) registers the same ID with the probe alone, so a CPU
// build still recognises the files and reports the provider unavailable.
// Written with AI assistance (Claude Code).
#include <gufo/ext/generated/realesrgan_constants.hpp>
#include <gufo/ext/image.hpp>
#include <gufo/ext/registry.hpp>

#include "image_runner.hpp"
#include "probe.hpp"

void realesrgan_provider_register(gufo::ext::Registry& registry) {
  using namespace gufo::models::realesrgan;
  registry.AddProvider(
      gufo::ext::generated::extension_realesrgan::kProvider_realesrgan);
  registry.AddImageProvider({
      .id = "realesrgan",
      .probe = &ProbeRealesrgan,
      .resolve = &ResolveRealesrganArtifacts,
      .create = nullptr,
      .create_with_options = &CreateRealesrganRunner,
  });
}
