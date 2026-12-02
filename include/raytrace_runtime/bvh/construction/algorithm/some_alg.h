#pragma once

#include <concepts>
#include <cstdint>

#include "raytrace_runtime/bvh/construction/partition.h"
#include "raytrace_runtime/scene.h"

namespace rtrt::bvh {

template <typename T>
concept SomePartitionAlg = requires(T algoritm,
                                    std::int32_t tri_st,
                                    std::int32_t tri_ed,
                                    const Scene& scene,
                                    std::span<int32_t> ids) {
  { algoritm(tri_st, tri_ed, scene, ids) } -> std::same_as<Partition>;
};

} // namespace rtrt::bvh