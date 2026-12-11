# Conformance notes

What this extension must prove before `gufo extension install` from the
registry (see Gufo `docs/internal/extension-conformance.md` and the
registry `REVIEW.md`). What has run is listed under Status; the rest is open.

## Status 0.2.0 (2026-12-11, upstream/main 09ab80f15, extension API 0.3.88)

Provider of the experimental `frame_postprocess` capability (gufo-org/gufo#1832)
instead of `image_generation`. Built on Windows against a fresh `upstream/main`
worktree (`windows-cpu-test`, clang-cl, `ENGINE_ENABLE_HIP=OFF`):

- Configure accepts the manifest (`capability: frame_postprocess`, options for
  `serve frame-postprocess`); `extension.json` validates against
  `schemas/extension.schema.json`.
- `gufo_upscale` and the four tests build; `realesrgan_request_mapping_test`
  now covers the declared factors (x2 / x4, x2 only with `--upscale-scale 2`),
  the per-call checks and the model ID. All four tests pass.
- HIP (`windows-release`, gfx1151, only `gufo3d;upscale` built in): `gufo.exe`
  links, `gufo diagnose --section extensions` lists `realesrgan` as available.
- GPU (gfx1151, Windows, 2026-12-11): `POST /v1/images/upscale` x2 / x4 of
  `general-x4v3` pixel-identical to 0.1.0 (960x544 in 44 ms, 1920x1088 in
  92 ms), all three weights run, `POST /v1/videos/upscale` x2 of a 2 s clip
  in 1.2 s.

## Status (2026-11-12, upstream/main 0d238d4f, extension API 0.3.4)

Built on Windows against a fresh `upstream/main` worktree with
`cmake --preset windows-cpu-test -DGUFO_EXTENSION_DIRS=<this dir>`
(clang-cl from TheRock 10.0.0, vcpkg x64-windows-release, `ENGINE_ENABLE_HIP=OFF`):

- Configure accepts the manifest and the recipe (public-surface check passes:
  only `<gufo/ext/...>` includes, link targets `gufo_ext_runtime` /
  `gufo_ext_core` / `hip::host`). `gufo_upscale` (host) and the four test
  executables build; `gufo_upscale_hip` is skipped (`requires: hip`) and
  the provider is registered as unavailable on this build.
- `ctest -L realesrgan`: 4 of 4 passed (`cpu_post`, `tile_plan`,
  `srvgg_weights`, `request_mapping`).
- `extension.json` validates against `schemas/extension.schema.json`
  (`tests/extensions/metadata_test.py --schema` plus the same validator on
  this manifest).
- After the rename to `upscale` (registry name; package targets
  `gufo_upscale` / `gufo_upscale_hip`, provider ID still `realesrgan`):
  configure accepts the renamed manifest, `gufo_upscale` and the four tests
  build (`-j 1`), and `ctest -L realesrgan` passes 4 of 4 again
  (2026-11-12 16:07, same `windows-cpu-test` tree on 0d238d4f).

What the build taught us:

1. `src/provider.cpp` + `src/image_runner.cpp` (HIP target) now carry the
   `ext::ImageRunner` over `Upscaler`, registered through
   `Registry::AddImageProvider` with `create_with_options`; the extension
   entry registers the GPU-free probe (`src/probe.cpp`) so a CPU build still
   recognises the files. The request mapping (`src/request_mapping.*`) is
   host-side and tested without weights.
2. `<gufo/ext/json.hpp>` re-exports `src/core/json.hpp` unchanged; the
   `json::Value` API the sources use (`parse`, `find`, `items`, `members`,
   `member_str`, `as_size`) is present. Image types come with
   `<gufo/ext/image.hpp>`, logging with `<gufo/ext/host.hpp>`. The only
   private header without a re-export is `src/models/rife/video_io.hpp`
   (FFmpeg reader), so `src/upscale_video.*` stay out of the build (TODO in
   `extension.cmake`).
3. The recipe may call `find_package`, but linking `OpenMP::OpenMP_CXX` fails
   the external-target validator on clang-cl (`-Xclang -fopenmp` is an
   "unvalidated compile option"). OpenMP is dropped; the `#pragma omp` loops
   in `cpu_post.cpp` run serially.
4. `tile_plan.hpp`: `PaddedTileSide` over-estimated the largest padded tile
   for two tiles per axis (edge tiles carry one halo, not two); it now
   enumerates the tiles like `TileAt`, and the test's exact-bound check
   passes.
5. `flake.lock`: not committed. It needs `nix flake lock` on Linux (narHash
   of the pinned Gufo input and its inputs); no Nix run has happened.
6. Platforms: the manifest lists only `windows`; Linux is not claimed until
   it has its own build and GPU evidence.

## Host constraints that shape the API

- The host validates every `/v1/images/edits` request before the runner:
  output `width`/`height` must be multiples of 32, at most 4096 per side and
  at most 4 megapixels (`src/cli/serve/image_api.cpp`). A native x4 of
  832x480 (3328x1920, 6.4 MP) and 1920x1080 (1080 is not a multiple of 32)
  are therefore rejected upstream; 1664x960 (x2) and 1920x1088 pass.
- `size=auto` is mapped by the host to about one megapixel at the image's
  aspect ratio, so the provider never sees "no size". `--upscale-scale`
  therefore means the largest magnification per axis (4 or 2); requests
  beyond it get HTTP 400 from `ValidateRequest`. A host-side `scale`
  parameter for edits would restore the old "no size = native x4" default.
- Fit is a centre crop (`Fit::kCrop`), as the former endpoint's default.

## Weight-free checks (must pass on every platform claimed)

- `realesrgan_cpu_post_test`, `realesrgan_tile_plan_test`,
  `realesrgan_srvgg_weights_test` (ctest label `realesrgan`).
- `gufo diagnose --section extensions --json`: provider `realesrgan`
  available on HIP builds, unavailable with a reason on CPU-only builds;
  keys, model IDs and options as in `extension.json`; no collision with an
  official extension (collision gate at configure).
- Public-surface check: only `<gufo/ext/...>` includes, only `gufo_ext_*`
  link targets (configure fails otherwise).
- `tests/extensions/metadata_test.py --schema` in the Gufo tree against this
  manifest is cheap and should pass.

## GPU run (2026-11-12, Windows 11, Strix Halo `gfx1151`)

- Gufo `main` 0d238d4f built with HIP (`windows-release`, clang-cl, TheRock
  ROCm 10.0.0, `-DGUFO_EXTENSIONS=` so nothing is built in; `-j 1`).
- `gufo extension install <this repo> --yes` into a separate
  `GUFO_EXTENSIONS_DIR`: the module (`gufo-ext-upscale.dll`) builds from the
  SDK of that tree, install reports `upscale 0.1.0`, tree digest
  `sha256:2ea5261513c2...` (commit 464ed8b). One compiler warning:
  unused function `ToFloat` in `upscaler.hip`.
- `gufo serve image --model realesr-general-x4v3.safetensors --upscale-scale 4`
  on a test port; `POST /v1/images/edits` (multipart, one PNG, `size`) with a
  480x272 RGB image. Sending `model=realesr-general-x4v3` returns 404
  `model_not_found` (the served ID is not the bare stem); without `model` the
  request succeeds.
- Reference: the same weights through `gufo serve upscale --device gpu` of
  gufo-studio-windows (in-tree copy of this upscaler), same image and size.

| Scale | Output | This extension | In-tree upscaler | Comparison |
|---|---|---|---|---|
| x2 | 960x544 | 0.051 s | 0.063 s | bit-identical (max diff 0) |
| x4 | 1920x1088 | 0.162 s | 0.160 s | bit-identical (max diff 0) |

Times are HTTP wall time per request including PNG coding, median of three
after one warm-up. Still open from the list below: the PyTorch reference
dump, the error and cancellation cases over HTTP, concurrent requests, the
FP32 path, the other two checkpoints and `check_install.py`.

## Real execution evidence (with weights)

- Independent numerical reference: PyTorch `SRVGGNetCompact` dump
  (`--reference DIR`, `manifest.json` with `{frame, file}` FP32 `[4h, 4w, 3]`)
  compared tile by tile; FP16 WMMA path within tolerance, FP32 path exact.
- `POST /v1/images/edits` over HTTP: one image, PNG/JPEG/WebP in, PNG out,
  explicit size vs scale 4 and 2, invalid input (no image, two images, LoRA,
  oversize) rejected with 400 before inference, cancellation, isolation
  between concurrent requests, replay with the same seed is identical.
- Performance: time per 832x480 frame and per 1920x1080 output on gfx1151,
  FP16 and FP32, with the tile size used; record Gufo revision, ROCm and
  driver.
- Install audit: `tools/extensions/check_install.py` with both notices
  (`LICENSE`, `NOTICE`) under `share/licenses/gufo/extensions/upscale/`.

## Registry release (later)

- Tag a commit, compute `tools/registry.py digest <dir>` in
  `gufo-org/gufo-extension`, open one PR with `extensions/upscale.json`
  (version, revision, digest, api_version, platforms), regenerated
  `index.json`, and the evidence above linked from this file.
