cmake_minimum_required(VERSION 3.25)

project(forgekeeper_gddr_bandwidth_harness VERSION 0.1.0 LANGUAGES CXX)

if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

option(FORGEGPU_GDDR_BUILD_CUDA "Build the CUDA benchmark executable" ON)
set(FORGEGPU_GDDR_CUDA_ARCHITECTURES "89;120" CACHE STRING
    "CUDA real architectures to compile; default targets SM 89 and SM 120")

add_library(forgegpu_gddr_common STATIC
    src/common.cpp
)
target_include_directories(forgegpu_gddr_common PUBLIC include)
target_compile_features(forgegpu_gddr_common PUBLIC cxx_std_20)
if(MSVC)
    target_compile_options(forgegpu_gddr_common PRIVATE /W4 /permissive- /EHsc)
endif()

# This executable is deliberately C++-only and never links CUDA, NVML, NVAPI,
# or a vendor control library.  It is the hard no-GPU planning surface.
add_executable(forgegpu_gddr_plan src/plan_main.cpp)
target_link_libraries(forgegpu_gddr_plan PRIVATE forgegpu_gddr_common)
target_compile_features(forgegpu_gddr_plan PRIVATE cxx_std_20)
if(MSVC)
    target_compile_options(forgegpu_gddr_plan PRIVATE /W4 /permissive- /EHsc)
endif()

if(FORGEGPU_GDDR_BUILD_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(NOT CMAKE_CUDA_COMPILER)
        message(FATAL_ERROR "FORGEGPU_GDDR_BUILD_CUDA=ON but no CUDA compiler was found")
    endif()
    enable_language(CUDA)

    add_executable(forgegpu_gddr_bench src/bench_main.cu)
    target_link_libraries(forgegpu_gddr_bench PRIVATE forgegpu_gddr_common)
    target_compile_features(forgegpu_gddr_bench PRIVATE cxx_std_20 cuda_std_20)
    set_target_properties(forgegpu_gddr_bench PROPERTIES
        CUDA_ARCHITECTURES "${FORGEGPU_GDDR_CUDA_ARCHITECTURES}"
        CUDA_SEPARABLE_COMPILATION OFF
        CUDA_RUNTIME_LIBRARY Static
    )
    if(MSVC)
        target_compile_options(forgegpu_gddr_bench PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:/W4;/permissive-;/EHsc>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/permissive->
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/wd4211>
        )
    endif()
endif()

include(CTest)
if(BUILD_TESTING)
    add_test(NAME gddr_plan_metadata
        COMMAND forgegpu_gddr_plan --allocation-mib 256 --warmups 2 --repetitions 5
    )
endif()
