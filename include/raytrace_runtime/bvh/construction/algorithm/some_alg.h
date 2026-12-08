#pragma once

#include <concepts>
#include <string>

#include "raytrace_runtime/bvh/construction/partition.h"

namespace rtrt::bvh {

template <typename T>
concept SomePartitionAlg = requires(T algorithm,
                                    std::span<const sycl::float3> vertices,
                                    std::span<sycl::int3> triangles) {
  { algorithm(vertices, triangles) } -> std::same_as<Partition>;
};

} // namespace rtrt::bvh