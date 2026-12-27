# upscale-gufo-extension

Real-ESRGAN image upscaling (x2 / x4) as a [Gufo](https://github.com/gufo-org/gufo)
extension. It runs the compact Real-ESRGAN models (`SRVGGNetCompact`:
realesr-animevideov3, realesr-general-x4v3, realesr-general-wdn-x4v3)
natively on HIP, to bring generated images and video frames to a delivery
size such as 1920x1088. The target is AMD Strix Halo (`gfx1151`) on Windows and Linux (Ubuntu 26.04,
`gufo-runtime:0.45.0` / Extension API `0.3.138`: builds cleanly and serves
`POST /v1/images/upscale` with `realesr-general-x4v3`, 64x64 -> 128x128 in
2.3 ms warm / 1269.8 ms cold).

**Status: version 0.2.0 (December 2026), provider of Gufo's experimental
`frame_postprocess` capability** (gufo-org/gufo#1832): `POST /v1/images/upscale`
and `POST /v1/videos/upscale` of `gufo serve frame-postprocess`. The CPU part
builds and its tests pass against upstream Gufo `main`; GPU run through the new
routes (gfx1151, Windows, 2026-12-11): x2 / x4 pixel-identical to 0.1.0, 960x544
in 44 ms, 1920x1088 in 92 ms, a 2 s clip x2 in 1.2 s. Version 0.1.0 (an `image_generation` provider behind
`/v1/images/edits`) was GPU validated on Strix Halo on 2026-11-12, bit-identical
to the in-tree upscaler of gufo-studio-windows. Open items are listed in
[CONFORMANCE.md](CONFORMANCE.md).

| Item | Value |
| --- | --- |
| Registry name | `upscale` (provider ID `realesrgan`) |
| Maintainer | [@D3rPapst](https://github.com/D3rPapst) |
| Extension API | `>= 0.3.82` (the experimental media capabilities of gufo-org/gufo#1832) |
| Platforms | windows, linux (Strix Halo `gfx1151`) |
| Capability | `frame_postprocess` (experimental), upscaling x2 / x4; no frame interpolation |
| Weights | Real-ESRGAN v0.2.5.0 `.pth`, converted to FP32 safetensors (not bundled) |
| License | MIT (this code); Real-ESRGAN architecture and weights BSD-3-Clause (see NOTICE) |

The HIP upscaler, the host helpers and the weight check come from
[gufo-studio-windows](https://github.com/D3rPapst/gufo-studio-windows), where
they ship inside `gufo serve upscale` and `gufo video-upscale`. The
`FramePostprocessRunner` glue is new in this repository.

## Install

Once a release is listed in the [Gufo extension registry](https://github.com/gufo-org/gufo-extension):

```sh
gufo extension install upscale
```

Before that, from a checkout or a pinned commit:

```sh
gufo extension install ./upscale-gufo-extension
gufo extension install https://github.com/D3rPapst/upscale-gufo-extension@<commit> --yes
```

Modules are compiled on install, so they need the Gufo SDK and the same
compiler / ROCm as the Gufo binary. After a Gufo update run
`gufo extension update`. On Windows a module is a DLL that loads only into
`gufo.exe`.

## Build with Gufo

### Linux (CMake, untested)

Add `"linux"` to `platforms` in `extension.json` first; Gufo refuses an
extension on a platform its manifest does not list.

```sh
cmake --preset release -DGUFO_EXTENSION_DIRS=/absolute/path/to/upscale-gufo-extension
cmake --build --preset release --parallel 4
./build/release/gufo diagnose --section extensions
```

### Windows (clang-cl, TheRock ROCm, vcpkg)

```powershell
python tools/windows/check_extension_packages.py --extension-dir D:\path\to\upscale-gufo-extension
cmake --preset windows-release -DGUFO_EXTENSION_DIRS=D:/path/to/upscale-gufo-extension
cmake --build --preset windows-release --parallel 4
.\build\windows-release\gufo.exe diagnose --section extensions
```

A CPU-only build (`ENGINE_ENABLE_HIP=OFF`) still builds the host library and
the tests; the provider then reports itself unavailable with a reason.

### Nix

`flake.nix` pins one Gufo revision. `flake.lock` is not committed: it needs a
`nix flake lock` run on Linux, which has not happened yet.

## Weights and licences

Download a checkpoint from the
[Real-ESRGAN v0.2.5.0 release](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0)
and convert it once. The converter needs only the Python standard library and
reads the pickle with a restricted unpickler (no code from the checkpoint
runs):

```sh
python -I tools/convert_realesrgan_pth.py realesr-animevideov3.pth realesr-animevideov3.safetensors
```

| Checkpoint | Use |
| --- | --- |
| `realesr-animevideov3` | anime / drawn video (default) |
| `realesr-general-x4v3` | general scenes |
| `realesr-general-wdn-x4v3` | general scenes, stronger denoising |

Real-ESRGAN (code and the released weights) is BSD-3-Clause, Copyright (c)
2021 Xintao Wang; its notice is reproduced in [NOTICE](NOTICE). Weights are
never bundled here. Model details and the numerical path are in
[docs/realesrgan.md](docs/realesrgan.md).

## Use

```sh
gufo serve frame-postprocess --model realesr-animevideov3.safetensors
```

`POST /v1/images/upscale` returns the image upscaled by `scale` (2 or 4) as a
PNG (`{"data": [{"b64_json": ...}]}`), synchronously:

```json
{"model": "realesr-animevideov3", "image": "data:image/png;base64,...", "scale": 2}
```

`POST /v1/videos/upscale` (`video` as upload or data URL, or `video_id`)
runs as a job; Gufo decodes the video, calls the provider once per frame,
encodes H.264 and copies the audio track. `scale` must be a declared factor:
x4 is the network's native output, x2 is that output resized with an
antialiased Lanczos-3 filter.

| Option | Meaning |
| --- | --- |
| `--upscale-scale` | Largest factor the provider declares: 4 (x2 and x4, default) or 2 (x2 only) |
| `--upscale-tile-pixels` | Largest tile per network pass, in input pixels (default 512 Ki) |
| `--upscale-fp32` | Direct FP32 convolutions instead of FP16 WMMA (validation path) |

The public model ID is the weight file's stem (`realesr-animevideov3`) unless
`--served-model-name` sets another.

## Limits

- Integer factors only: Gufo's `frame_postprocess` contract calls the
  provider with exactly x2 or x4 and checks the output size. A delivery size
  such as 1920x1080 from 832x480 (x2.25 with a crop), which the 0.1.0 image
  provider served through `size`, needs a resize after the upscale.
- Inputs up to 4096 pixels per side, outputs up to 8192 per side (x4 up to
  2048 input); Gufo also caps an image at 32 megapixels and a video frame at
  3840x2160 input.
- The alpha channel is dropped (the network takes opaque RGB).
- Large images are processed in tiles with a halo of one pixel per
  convolution, so tiling does not change the result.
- Frame interpolation (RIFE) is not part of this extension; the converter
  `tools/convert_rife_pth.py` is kept for a later provider.
- The NPU / ONNX Runtime path of gufo-studio-windows is not ported.
- `cpu_post.cpp` runs without OpenMP (the OpenMP target fails Gufo's
  external-extension compile-option check on clang-cl).

## Status

- 0.2.0: see the status line at the top; the GPU check of the new routes
  passed on 2026-12-11.
- 0.1.0 done: builds against upstream Gufo `main` 0d238d4f (Windows, `windows-cpu-test`
  preset); `ctest -L realesrgan` 4 of 4 pass (`cpu_post`, `tile_plan`,
  `srvgg_weights`, `request_mapping`); `extension.json` validates against
  Gufo's extension schema.
- GPU validated on Strix Halo, 2026-11-12 (Windows 11, `gfx1151`, TheRock
  ROCm 10.0.0): Gufo `main` 0d238d4f built with HIP (`windows-release`, no
  built-in extensions); this extension installed as a module with
  `gufo extension install` (commit 464ed8b). `realesr-general-x4v3`, 480x272
  test image: x2 (960x544) 0.051 s and x4 (1920x1088) 0.162 s per request
  (HTTP wall time, median of 3 after one warm-up). Both outputs are
  bit-identical (max difference 0) to `gufo serve upscale --device gpu` of
  gufo-studio-windows, where this upscaler runs in-tree.
- Pending: comparison against the PyTorch reference, the full HTTP test list,
  Linux, `flake.lock`, a tagged release and the registry entry. See
  [CONFORMANCE.md](CONFORMANCE.md).

## Release history

- 0.2.0 (unreleased): provider of the experimental `frame_postprocess`
  capability (`gufo serve frame-postprocess`, `POST /v1/images/upscale`,
  `POST /v1/videos/upscale`) instead of `image_generation` edits; declared
  factors x2 / x4; needs extension API 0.3.82.
- 0.1.0 (2026-11-12): first release. Extracted from gufo-studio-windows; ImageRunner glue,
  CPU build and weight-free tests against upstream 0d238d4f (2026-11-12);
  renamed to `upscale-gufo-extension`; module install and GPU run on Strix
  Halo (Windows), bit-identical to the in-tree upscaler.

## License

The extension source is released under the [MIT License](LICENSE). The
Real-ESRGAN architecture it ports and the model weights are BSD-3-Clause
(see [NOTICE](NOTICE)); weights are downloaded separately.

---

Written with AI assistance (Claude Code); reviewed by D3rPapst.
