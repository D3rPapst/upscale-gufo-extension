// Real-ESRGAN image provider (capability image_generation, edits only).
//
// Status: registration skeleton. The ImageRunner that wraps
// gufo::models::realesrgan::Upscaler (src/upscaler.hpp) is still to be
// written; see CONFORMANCE.md for the request mapping it must implement
// (reference image in ImageRequest::images[0], output size from width x
// height or --upscale-scale, Capabilities() = {edits = true}).
#include <gufo/ext/generated/realesrgan_constants.hpp>
#include <gufo/ext/image.hpp>
#include <gufo/ext/registry.hpp>

#include "upscaler.hpp"

namespace {

void RegisterProvider(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_realesrgan::kProvider_realesrgan);
  // TODO: gufo::ext::RegisterImageProvider({.id = "realesrgan",
  //   .probe = ProbeSafetensors, .create_with_options = CreateRunner});
}

}  // namespace

void realesrgan_provider_register(gufo::ext::Registry& registry) {
  RegisterProvider(registry);
}
