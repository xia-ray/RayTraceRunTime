#pragma once

#include <cstdint>
#include <limits>

#include <sycl/sycl.hpp>

namespace rtrt {

struct Ray {
  sycl::float3 position, direction;
};

/**
 * Stores information about an instance of ray-triangle intersection.
 *
 * A miss has infinite distance and tri_idx == -1. Hits index the reordered
 * Scene::indices.
 */
struct RayIntersection {
  float distance = std::numeric_limits<float>::infinity();
  sycl::float3 hit_pos{ 0 };
  int32_t tri_idx = -1;
  sycl::float3 normal{ 0 };
};

} // namespace rtrt