# Real-ESRGAN upscaling for Gufo

A [Gufo](https://github.com/gufo-org/gufo) extension that runs the compact
Real-ESRGAN video models (`SRVGGNetCompact`: realesr-animevideov3,
realesr-general-x4v3, realesr-general-wdn-x4v3) natively on HIP, to bring
generated images and video frames to a delivery size such as 1920x1080.

**Status: skeleton, not yet building.** The HIP upscaler, host helpers,
weight check and their tests come from
[gufo-studio-windows](https://github.com/D3rPapts/gufo-studio-windows), where
they ship inside `gufo serve upscale` and `gufo video-upscale`. What is still
missing for a working extension is listed in [CONFORMANCE.md](CONFORMANCE.md).

| Item | Value |
| --- | --- |
| Maintainer | D3rPapts (GitHub) |
| Extension API | `>= 0.3.0` (Gufo 0.34.0, revision `0d238d4f`) |
| Platforms | linux, windows (Strix Halo `gfx1151`; Windows evidence pending) |
| Capability | `image_generation`, reference-image edits only (`POST /v1/images/edits`) |
| Weights | Real-ESRGAN v0.2.5.0 `.pth`, converted to FP32 safetensors (see below) |
| License | BSD-3-Clause (code and weights); see LICENSE and NOTICE |

## Weights

Download a checkpoint from the Real-ESRGAN releases and convert it once. The
converter needs only the Python standard library and reads the pickle with a
restricted unpickler (no code from the checkpoint runs):

```sh
python -I tools/convert_realesrgan_pth.py realesr-animevideov3.pth realesr-animevideov3.safetensors
```

Weights are not bundled. The model details, variants and the exact numerical
path are described in [docs/realesrgan.md](docs/realesrgan.md).

## Build with Gufo

```sh
cmake --preset release -DGUFO_EXTENSION_DIRS=/absolute/path/to/realesrgan-gufo-extension
cmake --build --preset release --target gufo --parallel 4
./build/release/gufo diagnose --section extensions
```

or, once the runner exists, as a module:
`gufo extension install ./realesrgan-gufo-extension`.

## Use

```sh
gufo serve image --model realesr-animevideov3.safetensors --upscale-scale 4
```

`POST /v1/images/edits` with one reference image returns it upscaled; `size`
chooses the output, otherwise `--upscale-scale` (4 native, 2 = Lanczos-3
downscale of the x4 picture).

## Quality and limits

- The network output matches the PyTorch model (`basicsr` SRVGGNetCompact);
  tiling with a halo of one pixel per convolution does not change the result.
- Video upscaling (`src/upscale_video.*`) and the NPU / ONNX Runtime path are
  not wired in this extension yet.
- Quality report and benchmark numbers: pending, see CONFORMANCE.md.

## Release history

- 0.1.0 (unreleased): skeleton extracted from gufo-studio-windows.

## Notes

This repository is AI-assisted (Claude Code); the maintainer reviews and tests
every change before release.
