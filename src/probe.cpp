// Probe of a Real-ESRGAN weights file (probe.hpp).
// Written with AI assistance (Claude Code).
#include "probe.hpp"

#include <filesystem>
#include <system_error>

#include "srvgg_weights.hpp"

namespace gufo::models::realesrgan {

bool ResolveRealesrganArtifacts(std::string_view model_root,
                                std::string* error) {
  const std::filesystem::path path(model_root);
  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec)) {
    if (error != nullptr)
      *error = "not a file: " + path.string();
    return false;
  }
  SafetensorsHeader header;
  if (!ReadSafetensorsHeader(path, &header, error))
    return false;
  SrvggArchitecture architecture;
  return DescribeSrvgg(header, &architecture, error);
}

bool ProbeRealesrgan(std::string_view model_root) {
  try {
    std::string error;
    return ResolveRealesrganArtifacts(model_root, &error);
  } catch (...) {
    return false;
  }
}

}  // namespace gufo::models::realesrgan
