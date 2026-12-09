cmake_minimum_required(VERSION 3.25)

project(RayTraceRuntime LANGUAGES CXX)

include(FetchContent)
add_subdirectory(dep/fastgltf)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(IntelSYCL REQUIRED)

# library
add_library(raytrace_runtime INTERFACE)
target_include_directories(raytrace_runtime INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(raytrace_runtime INTERFACE cxx_std_20)
target_link_libraries(raytrace_runtime INTERFACE IntelSYCL::SYCL_CXX)
set(RTRT_SYCL_TARGETS "" CACHE STRING "Optional comma-separated SYCL device targets")
if(RTRT_SYCL_TARGETS)
    target_compile_options(raytrace_runtime INTERFACE "-fsycl-targets=${RTRT_SYCL_TARGETS}")
    target_link_options(raytrace_runtime INTERFACE "-fsycl-targets=${RTRT_SYCL_TARGETS}")
endif()

# experiment cases
add_executable(simple src/case/synthetic/simple.cpp)
target_link_libraries(simple PRIVATE raytrace_runtime fastgltf::fastgltf)
add_executable(benchmark src/case/synthetic/benchmark.cpp)
target_link_libraries(benchmark PRIVATE raytrace_runtime fastgltf::fastgltf)
add_executable(render src/case/render/render.cpp)
target_link_libraries(render PRIVATE raytrace_runtime fastgltf::fastgltf)
target_include_directories(render SYSTEM PRIVATE dep/stb)
foreach(case_target IN ITEMS simple benchmark render)
    target_include_directories(${case_target} PRIVATE src)
endforeach()
# fastgltf's accessor helpers instantiate half-float conversions. On Windows,
# IntelLLVM needs compiler-rt for those conversions even for float32 assets.
if(WIN32 AND CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    target_link_options(simple PRIVATE --rtlib=compiler-rt)
    target_link_options(benchmark PRIVATE --rtlib=compiler-rt)
    target_link_options(render PRIVATE --rtlib=compiler-rt)
endif()
