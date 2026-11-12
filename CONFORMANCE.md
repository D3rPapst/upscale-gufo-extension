# Conformance notes

What this extension must prove before `gufo extension install` from the
registry (see Gufo `docs/internal/extension-conformance.md` and the
registry `REVIEW.md`). Nothing below has run yet.

## Open work before the first build

1. `src/provider.cpp`: implement a `gufo::ext::ImageRunner` over
   `gufo::models::realesrgan::Upscaler` and register it with
   `RegisterImageProvider` (`probe` = safetensors header check from
   `srvgg_weights.hpp`, `create_with_options` reads `--upscale-*`).
   Mapping: `ImageRequest::images[0]` is the input; `width`/`height` give the
   output (fit = crop, as the server did), else `--upscale-scale`;
   `Capabilities()` returns `{edits = true, transparent_background = false}`;
   `ValidateRequest` rejects requests without exactly one image, with LoRAs,
   or with a side above 8192.
2. `src/upscaler.hip` and `src/srvgg_weights.cpp` include
   `<gufo/ext/json.hpp>` (was `src/core/json.hpp`); check that the public
   header covers what the files use.
3. `src/upscale_video.cpp` still includes `src/models/rife/video_io.hpp`
   (private). Either drop the video path from the extension or bring an
   FFmpeg reader under `src/` and declare `packages` (ffmpeg) in the manifest.
4. The OpenMP link is optional; confirm the recipe may call `find_package`,
   else move it into `packages`.
5. `flake.lock`: run `nix flake lock` on Linux; the Windows machine cannot.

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
  (`LICENSE`, `NOTICE`) under `share/licenses/gufo/extensions/realesrgan/`.

## Registry release (later)

- Tag a commit, compute `tools/registry.py digest <dir>` in
  `gufo-org/gufo-extension`, open one PR with `extensions/realesrgan.json`
  (version, revision, digest, api_version, platforms), regenerated
  `index.json`, and the evidence above linked from this file.
