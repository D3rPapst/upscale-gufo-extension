// Extension entry: nothing to register at extension level. The provider
// registers itself from the HIP target (provider.cpp); on a CPU-only build the
// host reports it as unavailable with a reason.
#include <gufo/ext/registry.hpp>

void realesrgan_register(gufo::ext::Registry& registry) { (void)registry; }
