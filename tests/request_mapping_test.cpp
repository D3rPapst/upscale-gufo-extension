// CPU tests for the host-side glue of the Real-ESRGAN frame_postprocess
// provider (request_mapping.hpp): start-up options, the declared
// capabilities, the per-call checks (declared factor, buffer, output cap),
// the model ID and the RGBA <-> RGB24 conversion. No weights, no GPU.
// Written with AI assistance (Claude Code).
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "request_mapping.hpp"

namespace esr = gufo::models::realesrgan;
namespace ext = gufo::ext;

namespace {

int failures = 0;

void Expect(bool condition, const std::string& what) {
  if (!condition) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

ext::ImageBuffer Picture(int w, int h) {
  ext::ImageBuffer image;
  image.width = w;
  image.height = h;
  image.rgba.resize(static_cast<std::size_t>(w) * h * 4);
  for (std::size_t i = 0; i < image.rgba.size(); ++i)
    image.rgba[i] = static_cast<std::uint8_t>(i * 7 + 3);
  return image;
}

/// The error CheckUpscaleCall reports, "" when the call is accepted.
std::string Rejection(const ext::ImageBuffer& input, int factor,
                      const esr::RunnerSettings& settings) {
  std::string error;
  if (esr::CheckUpscaleCall(input, factor, settings, &error))
    return "";
  return error.empty() ? "<no message>" : error;
}

void TestSettings() {
  esr::RunnerSettings settings;
  std::string error;
  ext::ParsedOptions none;
  Expect(esr::ParseRunnerSettings(none, &settings, &error), "defaults parse");
  Expect(settings.scale == 4 && settings.tile_pixels == 0 && !settings.fp32,
         "defaults: scale 4, default tile, fp16");

  ext::ParsedOptions given;
  given[esr::kOptionScale] = std::int64_t{2};
  given[esr::kOptionTilePixels] = std::int64_t{65536};
  given[esr::kOptionFp32] = true;
  Expect(esr::ParseRunnerSettings(given, &settings, &error), "options parse");
  Expect(settings.scale == 2, "scale 2 taken");
  Expect(settings.tile_pixels == 65536, "tile pixels taken");
  Expect(settings.fp32, "fp32 taken");

  ext::ParsedOptions bad_scale;
  bad_scale[esr::kOptionScale] = std::int64_t{3};
  Expect(!esr::ParseRunnerSettings(bad_scale, &settings, &error) &&
             error.find("2 or 4") != std::string::npos,
         "scale 3 rejected: " + error);

  ext::ParsedOptions bad_tile;
  bad_tile[esr::kOptionTilePixels] = std::int64_t{0};
  Expect(!esr::ParseRunnerSettings(bad_tile, &settings, &error),
         "tile 0 rejected");

  // A value of the wrong type never reaches a provider (the host parses by
  // the manifest type), but it must not crash either.
  ext::ParsedOptions wrong_type;
  wrong_type[esr::kOptionScale] = std::string("4");
  Expect(!esr::ParseRunnerSettings(wrong_type, &settings, &error),
         "wrong option type reported, not thrown");
}

void TestCapabilities() {
  const esr::RunnerSettings x4{.scale = 4};
  const esr::RunnerSettings x2{.scale = 2};
  const auto c4 = esr::FrameCapabilities(x4);
  Expect(c4.upscale_factors == std::vector<int>({2, 4}),
         "--upscale-scale 4 declares x2 and x4");
  Expect(!c4.interpolate && c4.max_interpolation_times == 0,
         "no interpolation");
  Expect(c4.max_input_width == 4096 && c4.max_input_height == 4096,
         "input bound 4096");
  Expect(c4.request_options.empty(), "no per-request options");
  Expect(esr::FrameCapabilities(x2).upscale_factors == std::vector<int>({2}),
         "--upscale-scale 2 declares x2 only");
}

void TestValidation() {
  const esr::RunnerSettings x4{.scale = 4};
  const esr::RunnerSettings x2{.scale = 2};

  Expect(Rejection(Picture(832, 480), 4, x4).empty(), "832x480 x4 accepted");
  Expect(Rejection(Picture(832, 480), 2, x4).empty(), "832x480 x2 accepted");
  Expect(Rejection(Picture(832, 480), 2, x2).empty(),
         "x2 at --upscale-scale 2 accepted");
  Expect(Rejection(Picture(832, 480), 4, x2).find("not 4") !=
             std::string::npos,
         "x4 at --upscale-scale 2 rejected");
  Expect(Rejection(Picture(16, 16), 3, x4).find("2 or 4") !=
             std::string::npos,
         "x3 rejected");
  Expect(Rejection(Picture(2049, 16), 4, x4).find("limited") !=
             std::string::npos,
         "x4 output side above 8192 rejected");
  Expect(Rejection(Picture(2048, 2048), 4, x4).empty(),
         "x4 to exactly 8192 accepted");
  Expect(Rejection(Picture(4097, 8), 2, x4).find("limited") !=
             std::string::npos,
         "x2 output side above 8192 rejected");

  ext::ImageBuffer empty;
  Expect(Rejection(empty, 4, x4).find("empty") != std::string::npos,
         "empty frame rejected");
  ext::ImageBuffer short_buffer = Picture(8, 8);
  short_buffer.rgba.resize(16);
  Expect(Rejection(short_buffer, 4, x4).find("short") != std::string::npos,
         "short buffer rejected");
}

void TestModelId() {
  Expect(esr::ModelIdFromPath("D:/models/realesr-general-x4v3.safetensors") ==
             "realesr-general-x4v3",
         "model ID from the file stem");
  Expect(esr::ModelIdFromPath("realesr-animevideov3.safetensors") ==
             "realesr-animevideov3",
         "model ID without a folder");
  Expect(esr::ModelIdFromPath("") == "realesrgan", "fallback model ID");
}

void TestConversion() {
  const auto picture = Picture(5, 3);
  const auto rgb = esr::Rgb24FromRgba(picture);
  Expect(rgb.size() == 5 * 3 * 3, "rgb24 size");
  bool same = true;
  for (std::size_t i = 0; i < 15; ++i)
    for (std::size_t c = 0; c < 3; ++c)
      same = same && rgb[i * 3 + c] == picture.rgba[i * 4 + c];
  Expect(same, "rgb24 keeps the colour channels");

  const auto back = esr::RgbaFromRgb24(5, 3, rgb.data());
  Expect(back.width == 5 && back.height == 3 && back.rgba.size() == 60,
         "rgba geometry");
  bool opaque = true;
  for (std::size_t i = 0; i < 15; ++i) {
    opaque = opaque && back.rgba[i * 4 + 3] == 255;
    for (std::size_t c = 0; c < 3; ++c)
      same = same && back.rgba[i * 4 + c] == rgb[i * 3 + c];
  }
  Expect(same, "rgba round trip keeps the colour channels");
  Expect(opaque, "rgba output is opaque");

  ext::ImageBuffer truncated = Picture(4, 4);
  truncated.rgba.resize(10);
  bool threw = false;
  try {
    (void)esr::Rgb24FromRgba(truncated);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  Expect(threw, "short buffer rejected");
}

}  // namespace

int main() {
  TestSettings();
  TestCapabilities();
  TestValidation();
  TestModelId();
  TestConversion();
  if (failures != 0) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "realesrgan_request_mapping_test: ok\n";
  return 0;
}
