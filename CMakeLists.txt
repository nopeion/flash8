cmake_minimum_required(VERSION 3.24)
project(flash8 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# CUDA is optional: enable with -DF8_WITH_CUDA=ON once the toolkit is installed.
option(F8_WITH_CUDA "Build CUDA kernels" OFF)
option(F8_AVX512 "Enable AVX-512 on MSVC" ON)

find_package(Threads REQUIRED)

add_library(f8_common STATIC
    src/core/mmap.cpp
    src/format/gguf.cpp
    src/format/json.cpp
    src/format/tokenizer.cpp
    src/model/config.cpp
    src/model/gdn_layer.cpp
    src/model/model.cpp
    src/model/muse_model.cpp
    src/ops/cpu/attn.cpp
    src/ops/cpu/indexer.cpp
    src/ops/cpu/basic.cpp
    src/ops/cpu/conv.cpp
    src/ops/cpu/hc.cpp
    src/ops/cpu/kda.cpp
    src/ops/cpu/moe.cpp
    src/ops/cpu/ple.cpp
    src/ops/cpu/quant_dequant.cpp
    src/ops/cpu/quant_moe_decode.cpp
    src/ops/cpu/quant_moe_batch.cpp
)
target_include_directories(f8_common PUBLIC src)
target_compile_options(f8_common PRIVATE
    $<$<AND:$<CXX_COMPILER_ID:MSVC>,$<BOOL:${F8_AVX512}>>:/O2 /Ob3 /Oi /Ot /Gw /arch:AVX512 /EHsc /Zc:__cplusplus>
    $<$<AND:$<CXX_COMPILER_ID:MSVC>,$<NOT:$<BOOL:${F8_AVX512}>>>:/O2 /Ob3 /Oi /Ot /Gw /arch:AVX2 /EHsc /Zc:__cplusplus>
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-O3 -march=native>
)

add_executable(gguf_info tools/gguf_info.cpp)
target_link_libraries(gguf_info PRIVATE f8_common Threads::Threads)

add_executable(compare_logits tools/compare_logits.cpp)
target_link_libraries(compare_logits PRIVATE f8_common Threads::Threads)

add_executable(hwbench_nvme tools/hwbench_nvme.cpp)
target_link_libraries(hwbench_nvme PRIVATE Threads::Threads)

add_executable(test_gguf tests/test_gguf.cpp)
target_link_libraries(test_gguf PRIVATE f8_common Threads::Threads)

add_executable(test_tokenizer tests/test_tokenizer.cpp)
target_link_libraries(test_tokenizer PRIVATE f8_common Threads::Threads)

add_executable(test_server tests/test_server.cpp)
target_link_libraries(test_server PRIVATE f8_common)

add_executable(test_kda tests/test_kda.cpp)
target_link_libraries(test_kda PRIVATE f8_common Threads::Threads)

add_executable(test_layers tests/test_layers.cpp)
target_link_libraries(test_layers PRIVATE f8_common Threads::Threads)

add_executable(test_gdn_layer tests/test_gdn_layer.cpp)
target_link_libraries(test_gdn_layer PRIVATE f8_common Threads::Threads)

add_executable(test_qsa tests/test_qsa.cpp)
target_link_libraries(test_qsa PRIVATE f8_common Threads::Threads)

enable_testing()
add_test(NAME gguf COMMAND test_gguf)
add_test(NAME tokenizer COMMAND test_tokenizer)
add_test(NAME server COMMAND test_server)
add_test(NAME kda COMMAND test_kda)
add_test(NAME layers COMMAND test_layers)
add_test(NAME gdn_layer COMMAND test_gdn_layer)
add_test(NAME qsa COMMAND test_qsa)

if(F8_WITH_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    add_compile_definitions(F8_CUDA=1)
    if(NOT CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 89)
    endif()
    add_library(f8_cuda STATIC
        src/ops/cuda/cuda_gemm.cu
        src/ops/cuda/cuda_gdn_hc.cu
        src/ops/cuda/cuda_qsa.cu
        src/ops/cuda/cuda_moe.cu
        src/ops/cuda/cuda_dense.cu
        src/ops/cuda/cuda_dflash.cu
        src/model/cuda_engine_init.cpp
        src/model/cuda_engine_decode.cpp
        src/model/cuda_engine_prefill.cpp
        src/model/cuda_engine_spec.cpp
        src/model/cuda_engine_session.cpp
        src/model/muse_cuda_engine.cpp
    )
    target_include_directories(f8_cuda PUBLIC src)
    target_link_libraries(f8_cuda PUBLIC f8_common CUDA::cudart)
    target_compile_options(f8_cuda PRIVATE
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>,$<BOOL:${F8_AVX512}>>:/O2 /Ob3 /Oi /Ot /Gw /arch:AVX512 /EHsc /Zc:__cplusplus>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>,$<NOT:$<BOOL:${F8_AVX512}>>>:/O2 /Ob3 /Oi /Ot /Gw /arch:AVX2 /EHsc /Zc:__cplusplus>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O3 -march=native>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>
    )

    add_executable(test_cuda_smoke tests/cuda_smoke.cu)
    add_test(NAME cuda_smoke COMMAND test_cuda_smoke)

    add_executable(test_muse_cuda tests/test_muse_cuda.cpp)
    target_link_libraries(test_muse_cuda PRIVATE f8_cuda Threads::Threads)
    add_test(NAME muse_cuda COMMAND test_muse_cuda)

    add_executable(hwbench tools/hwbench.cu)

    add_executable(bench_cuda tools/bench_cuda.cpp)
    target_link_libraries(bench_cuda PRIVATE f8_cuda Threads::Threads)

    add_executable(flash8_server
        tools/flash8_server.cpp
        src/server/http_server.cpp
    )
    target_link_libraries(flash8_server PRIVATE f8_cuda Threads::Threads $<$<BOOL:${WIN32}>:ws2_32>)

    message(STATUS "CUDA enabled for sm_${CMAKE_CUDA_ARCHITECTURES}")
endif()
