# The shared qwen4exp engine. Built only when a model extension links it.

# HIP-free parts: continuation layout and disk-cache identity, bench YaRN.
add_library(gufo_qwen_qwen4exp_engine_host STATIC EXCLUDE_FROM_ALL
  bench_yarn.cpp
  continuation_identity.cpp
  continuation_layout.cpp
  distributed/rdma_gid.cpp
  distributed/tp_partition.cpp
  weight_source.cpp)
set_target_properties(gufo_qwen_qwen4exp_engine_host PROPERTIES
  POSITION_INDEPENDENT_CODE ON)
target_include_directories(gufo_qwen_qwen4exp_engine_host PUBLIC
  ${PROJECT_SOURCE_DIR})
target_link_libraries(gufo_qwen_qwen4exp_engine_host PUBLIC
  gufo_core
  gufo_qwen_qwen4exp_model
  gufo_qwen_text)

if (NOT ENGINE_ENABLE_HIP)
  return()
endif()

set(QWEN4EXP_ENGINE_HIP_SOURCES
  rocm/dflash2.hip
  rocm/draft_head.hip.cpp
  rocm/kernels.hip.cpp
  rocm/kernels_attention.hip.cpp
  rocm/kernels_gdn.hip.cpp
  rocm/kernels_gemm.hip.cpp
  rocm/kernels_small_gemm.hip.cpp
  rocm/kernels_moe.hip.cpp
  rocm/kernels_tp.hip.cpp
  rocm/w8a8_wave64.hip)
add_library(gufo_qwen_qwen4exp_engine STATIC EXCLUDE_FROM_ALL
  continuation_adapter.cpp
  dflash2.cpp
  drivers.cpp
  engine.cpp
  rocm/batch.cpp
  rocm/blaslt.cpp
  rocm/device_model.cpp
  rocm/device_model_tp.cpp
  rocm/executor.cpp
  rocm/executor_layers.cpp
  rocm/executor_passes.cpp
  rocm/executor_tp.cpp
  rocm/stages.cpp
  runner.cpp
  ${QWEN4EXP_ENGINE_HIP_SOURCES})
set_source_files_properties(${QWEN4EXP_ENGINE_HIP_SOURCES}
  TARGET_DIRECTORY gufo_qwen_qwen4exp_engine
  PROPERTIES LANGUAGE HIP)
set_source_files_properties(rocm/w8a8_wave64.hip
  TARGET_DIRECTORY gufo_qwen_qwen4exp_engine
  PROPERTIES COMPILE_OPTIONS "-mwavefrontsize64")
# The draft head quantizer keeps ggml's IEEE single-precision rounding.
set_source_files_properties(rocm/draft_head.hip.cpp
  TARGET_DIRECTORY gufo_qwen_qwen4exp_engine
  PROPERTIES COMPILE_OPTIONS
  "${GUFO_CLANG_OPTION}-fno-fast-math;${GUFO_CLANG_OPTION}-ffp-contract=off")
set_target_properties(gufo_qwen_qwen4exp_engine PROPERTIES
  POSITION_INDEPENDENT_CODE ON)
target_compile_options(gufo_qwen_qwen4exp_engine PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O2>
  $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;${GUFO_CLANG_OPTION}-ffast-math;${GUFO_CLANG_OPTION}-fno-finite-math-only;-Wno-unused-command-line-argument>)
target_include_directories(gufo_qwen_qwen4exp_engine SYSTEM PUBLIC
  ${HIPCUB_INCLUDE_DIR}
  ${ROCPRIM_INCLUDE_DIR}
  ${ROCWMMA_INCLUDE_DIR})
target_include_directories(gufo_qwen_qwen4exp_engine PUBLIC
  ${PROJECT_SOURCE_DIR})
target_link_libraries(gufo_qwen_qwen4exp_engine PUBLIC
  gufo_platform
  gufo_qwen_qwen4exp_engine_host
  gufo_qwen_qwen4exp_kernels
  gufo_qwen_qwen4exp_mmq
  gufo_qwen_qwen4exp_model
  gufo_qwen_kernels
  gufo_qwen_vision
  gufo_qwen_text
  gufo_qwen_draft_vocab
  gufo_qwen_hip_common
  gufo_cache_hip
  gufo_compare
  hip::host
  roc::hipblas
  roc::hipblaslt)

# TP=2 native RDMA adapter: an optional build with libibverbs. Only models
# whose ModelTraits::supports_tp2() holds accept a TP=2 launch.
if (GUFO_ENABLE_TP2_RDMA)
  find_package(PkgConfig REQUIRED)
  find_package(Threads REQUIRED)
  # GLOBAL: the root link-graph report resolves this library's interface.
  pkg_check_modules(IBVERBS REQUIRED IMPORTED_TARGET GLOBAL libibverbs)
  add_library(gufo_qwen_qwen4exp_engine_rdma STATIC EXCLUDE_FROM_ALL
    rocm/verbs.cpp)
  target_compile_features(gufo_qwen_qwen4exp_engine_rdma PRIVATE cxx_std_20)
  target_include_directories(gufo_qwen_qwen4exp_engine_rdma PRIVATE
    ${PROJECT_SOURCE_DIR})
  target_link_libraries(gufo_qwen_qwen4exp_engine_rdma PRIVATE
    PkgConfig::IBVERBS Threads::Threads hip::host)
  target_link_libraries(gufo_qwen_qwen4exp_engine PRIVATE
    gufo_qwen_qwen4exp_engine_rdma)
  target_compile_definitions(gufo_qwen_qwen4exp_engine PRIVATE
    GUFO_ENABLE_TP2_RDMA=1)
endif()
