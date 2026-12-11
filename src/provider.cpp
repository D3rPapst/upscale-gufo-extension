// Real-ESRGAN provider (experimental capability frame_postprocess, upscaling
// only): the HIP target's registration with the runner factory. The
// extension entry (extension.cpp) registers the same ID with the probe
// alone, so a CPU build still recognises the files and reports the provider
// unavailable.
// Written with AI assistance (Claude Code).
#include <gufo/ext/experimental/frame_postprocess.hpp>
#include <gufo/ext/generated/upscale_constants.hpp>
#include <gufo/ext/registry.hpp>

#include "frame_runner.hpp"
#include "probe.hpp"

void realesrgan_provider_register(gufo::ext::Registry& registry) {
  using namespace gufo::models::realesrgan;
  registry.AddProvider(
      gufo::ext::generated::extension_upscale::kProvider_realesrgan);
  gufo::ext::experimental::RegisterFramePostprocessProvider({
      .id = "realesrgan",
      .probe = &ProbeRealesrgan,
      .resolve = &ResolveRealesrganArtifacts,
      .create = &CreateRealesrganFrameRunner,
  });
}
