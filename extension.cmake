# Real-ESRGAN SRVGGNetCompact upscaling as a Gufo extension.
#
# Host side (no GPU): tiling plan, pixel shuffle, residual and OpenCV-exact
# INTER_AREA fitting (cpu_post), safetensors header / architecture check of
# the converted weights (srvgg_weights), the GPU-free probe and the request
# mapping of the image capability (request_mapping), and the extension
# entry. The HIP target carries the upscaler kernels, the ext::ImageRunner
# and the provider registration.
#
# TODO(video): src/upscale_video.{hpp,cpp} (whole-file video upscaling) stay
# out of the build. They depend on the private FFmpeg reader
# src/models/rife/video_io.hpp of gufo-studio-windows, which has no
# <gufo/ext/...> re-export; bringing them back needs an FFmpeg reader under
# src/ and `packages` (ffmpeg) in the manifest.

gufo_extension_target(
  NAME gufo_realesrgan
  SOURCES
    src/cpu_post.cpp
    src/srvgg_weights.cpp
    src/request_mapping.cpp
    src/probe.cpp
    src/extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
)

if(TARGET gufo_realesrgan)
  target_include_directories(gufo_realesrgan PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}/src>"
  )
  # No OpenMP: on clang-cl the OpenMP::OpenMP_CXX target adds
  # `-Xclang -fopenmp`, which Gufo's external-extension validator rejects
  # ("unvalidated compile option"). The `#pragma omp` loops in cpu_post.cpp
  # (CPU/NPU post-processing, not the HIP image path) then run serially.
endif()

gufo_extension_target(
  NAME gufo_realesrgan_hip
  SOURCES
    src/image_runner.cpp
    src/provider.cpp
  LINK_LIBRARIES
    gufo_realesrgan
    gufo_ext_runtime
    hip::host
)

if(TARGET gufo_realesrgan_hip)
  gufo_extension_hip_sources(gufo_realesrgan_hip
    SOURCES
      src/upscaler.hip
  )
  target_compile_definitions(gufo_realesrgan_hip PUBLIC ENGINE_ENABLE_HIP=1)
  target_compile_options(gufo_realesrgan_hip PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3>)
  target_include_directories(gufo_realesrgan_hip PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}/src>"
  )
endif()

# Weight-free tests (role: test, built under BUILD_TESTING only). They are
# their own executables, so they link the service implementations
# (gufo_ext_core: JSON for the safetensors header) that the gufo executable
# otherwise supplies.
set(_gufo_realesrgan_test_libs gufo_realesrgan gufo_ext_runtime gufo_ext_core)

gufo_extension_target(
  NAME realesrgan_cpu_post_test
  SOURCES tests/cpu_post_test.cpp
  LINK_LIBRARIES ${_gufo_realesrgan_test_libs}
)
gufo_extension_target(
  NAME realesrgan_tile_plan_test
  SOURCES tests/tile_plan_test.cpp
  LINK_LIBRARIES ${_gufo_realesrgan_test_libs}
)
gufo_extension_target(
  NAME realesrgan_srvgg_weights_test
  SOURCES tests/srvgg_weights_test.cpp
  LINK_LIBRARIES ${_gufo_realesrgan_test_libs}
)
gufo_extension_target(
  NAME realesrgan_request_mapping_test
  SOURCES tests/request_mapping_test.cpp
  LINK_LIBRARIES ${_gufo_realesrgan_test_libs}
)
foreach(t realesrgan_cpu_post_test realesrgan_tile_plan_test
          realesrgan_srvgg_weights_test realesrgan_request_mapping_test)
  if(TARGET ${t})
    add_test(NAME ${t} COMMAND ${t})
    set_tests_properties(${t} PROPERTIES LABELS "cpu;realesrgan")
  endif()
endforeach()

# Source extensions own installation of their notices.
install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE" "${GUFO_EXTENSION_BUILD_ROOT}/NOTICE"
  DESTINATION share/licenses/gufo/extensions/realesrgan)
