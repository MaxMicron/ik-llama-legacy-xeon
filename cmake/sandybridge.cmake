# SPDX-License-Identifier: MIT
# All compilation units (including common, the server and the CLI) must use
# the same target, even when the Docker builder has a newer CPU.
if (NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$"
    OR NOT CMAKE_C_COMPILER_ID MATCHES "^(GNU|Clang)$" OR NOT CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang)$")
    message(FATAL_ERROR "LLAMA_SANDYBRIDGE requires Linux x86-64 and GCC or Clang")
endif()
foreach(flag NATIVE AVX2 AVXVNNI AVX512 AVX512_VBMI AVX512_VNNI AVX512_BF16 FMA F16C
             IQK_FLASH_ATTENTION IQK_FA_ALL_QUANTS NUMA_SHARD CUDA HIPBLAS VULKAN SYCL CANN MUSA RPC)
    set(GGML_${flag} OFF CACHE BOOL "Disabled for Sandy Bridge" FORCE)
endforeach()
# Keep the IQK interface for expert scheduling and use the AVX1 backend.
set(GGML_AVX ON CACHE BOOL "Use AVX" FORCE)
set(GGML_IQK_MUL_MAT ON CACHE BOOL "Use the IQK matrix interface" FORCE)
set(GGML_EXPERT_CHUNKING ON CACHE BOOL "Schedule chunks of active experts" FORCE)
add_compile_definitions(GGML_SANDYBRIDGE)
add_compile_options(-march=sandybridge -mtune=sandybridge -mno-avx2 -mno-fma -mno-f16c
                    -mno-bmi -mno-bmi2 -mno-avx512f -ffp-contract=off)
message(STATUS "Sandy Bridge CPU profile: AVX1, 128-bit integer SIMD, software FP16")
