#pragma once

#include <concepts>
#include <cstdint>

#include "raytrace_runtime/bvh/construction/partition.h"
#include "raytrace_runtime/scene.h"

namespace rtrt::bvh {

template <typename T>
concept SomePartitionAlg = requires(T algoritm,
                                    std::span<const sycl::float3> vertices,
                                    std::span<sycl::int3> triangles) {
  { algoritm(vertices, triangles) } -> std::same_as<Partition>;
};

} // namespace rtrt::bvh