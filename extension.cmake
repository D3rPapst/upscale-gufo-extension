# Real-ESRGAN SRVGGNetCompact upscaling as a Gufo extension.
#
# Host side (no GPU): tiling plan, pixel shuffle, residual and OpenCV-exact
# INTER_AREA fitting (cpu_post), safetensors header / architecture check of
# the converted weights (srvgg_weights). The HIP target carries the upscaler
# kernels and the image provider.

gufo_extension_target(
  NAME gufo_realesrgan
  SOURCES
    src/cpu_post.cpp
    src/srvgg_weights.cpp
    src/extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
)

if(TARGET gufo_realesrgan)
  target_include_directories(gufo_realesrgan PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}/src>"
  )
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(gufo_realesrgan PRIVATE OpenMP::OpenMP_CXX)
  endif()
endif()

gufo_extension_target(
  NAME gufo_realesrgan_hip
  SOURCES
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

# Weight-free tests (role: test, built under BUILD_TESTING only).
gufo_extension_target(
  NAME realesrgan_cpu_post_test
  SOURCES tests/cpu_post_test.cpp
  LINK_LIBRARIES gufo_realesrgan
)
gufo_extension_target(
  NAME realesrgan_tile_plan_test
  SOURCES tests/tile_plan_test.cpp
  LINK_LIBRARIES gufo_realesrgan
)
gufo_extension_target(
  NAME realesrgan_srvgg_weights_test
  SOURCES tests/srvgg_weights_test.cpp
  LINK_LIBRARIES gufo_realesrgan
)
foreach(t realesrgan_cpu_post_test realesrgan_tile_plan_test realesrgan_srvgg_weights_test)
  if(TARGET ${t})
    add_test(NAME ${t} COMMAND ${t})
    set_tests_properties(${t} PROPERTIES LABELS "cpu;realesrgan")
  endif()
endforeach()

# Source extensions own installation of their notices.
install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE" "${GUFO_EXTENSION_BUILD_ROOT}/NOTICE"
  DESTINATION share/licenses/gufo/extensions/realesrgan)
