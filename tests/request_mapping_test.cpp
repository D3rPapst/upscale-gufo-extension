// CPU tests for the host-side glue of the Real-ESRGAN image provider
// (request_mapping.hpp): start-up options, request validation against the
// capability contract (one reference image, no LoRA, size cap) and the
// RGBA <-> RGB24 conversion. No weights, no GPU.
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

ext::ImageRequest Request(int in_w, int in_h, int out_w, int out_h) {
  ext::ImageRequest request;
  request.images.push_back(Picture(in_w, in_h));
  request.width = out_w;
  request.height = out_h;
  return request;
}

/// The message of the std::invalid_argument `request` raises, "" when none.
std::string Rejection(const ext::ImageRequest& request,
                      const esr::RunnerSettings& settings) {
  try {
    esr::ValidateUpscaleRequest(request, settings);
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return "";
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

void TestValidation() {
  const esr::RunnerSettings x4{.scale = 4};
  const esr::RunnerSettings x2{.scale = 2};

  Expect(Rejection(Request(832, 480, 1920, 1080), x4).empty(),
         "832x480 -> 1920x1080 at x4 accepted");
  Expect(Rejection(Request(832, 480, 3328, 1920), x4).empty(),
         "native x4 accepted");
  Expect(Rejection(Request(832, 480, 1664, 960), x2).empty(),
         "native x2 accepted");
  Expect(Rejection(Request(832, 480, 416, 240), x4).empty(),
         "downscale accepted");

  Expect(Rejection(Request(832, 480, 3329, 1920), x4).find("exceeds") !=
             std::string::npos,
         "one pixel above x4 rejected");
  Expect(Rejection(Request(832, 480, 1920, 1080), x2).find("exceeds") !=
             std::string::npos,
         "1920x1080 at --upscale-scale 2 rejected (height 2.25x)");

  ext::ImageRequest none;
  none.width = 64;
  none.height = 64;
  Expect(Rejection(none, x4).find("exactly one") != std::string::npos,
         "no image rejected");

  auto two = Request(16, 16, 64, 64);
  two.images.push_back(Picture(16, 16));
  Expect(Rejection(two, x4).find("exactly one") != std::string::npos,
         "two images rejected");

  auto lora = Request(16, 16, 64, 64);
  lora.loras.push_back(ext::ImageLora{.name = "x", .scale = 1});
  Expect(Rejection(lora, x4).find("LoRA") != std::string::npos,
         "LoRA rejected");

  Expect(Rejection(Request(4096, 4096, 8193, 8192), x4).find("limited") !=
             std::string::npos,
         "side above 8192 rejected");
  Expect(Rejection(Request(16, 16, 0, 64), x4).find("limited") !=
             std::string::npos,
         "zero width rejected");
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
  TestValidation();
  TestConversion();
  if (failures != 0) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "realesrgan_request_mapping_test: ok\n";
  return 0;
}
