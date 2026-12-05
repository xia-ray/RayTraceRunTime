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
add_executable(packing src/case/synthetic/packing.cpp)
target_link_libraries(packing PRIVATE raytrace_runtime fastgltf::fastgltf)
add_executable(continuation src/case/synthetic/continuation.cpp)
target_link_libraries(continuation PRIVATE raytrace_runtime fastgltf::fastgltf)
add_executable(compare src/case/synthetic/compare.cpp)
target_link_libraries(compare PRIVATE raytrace_runtime fastgltf::fastgltf)
# fastgltf's accessor helpers instantiate half-float conversions. On Windows,
# IntelLLVM needs compiler-rt for those conversions even for float32 assets.
if(WIN32 AND CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    target_link_options(simple PRIVATE --rtlib=compiler-rt)
    target_link_options(packing PRIVATE --rtlib=compiler-rt)
    target_link_options(continuation PRIVATE --rtlib=compiler-rt)
    target_link_options(compare PRIVATE --rtlib=compiler-rt)
endif()

# tests
include(CTest)
if(BUILD_TESTING)
    add_executable(scene_test tests/scene_test.cpp)
    target_link_libraries(scene_test PRIVATE raytrace_runtime)
    add_test(NAME scene COMMAND scene_test)
endif()
