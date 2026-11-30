#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

namespace rtrt {

struct Ray {
  sycl::float3 position, direction;
};

/**
 * Stores information about an instance of ray-triangle intersection.
 *
 * If no-hit, distance < 0.
 */
struct RayIntersection {
  float distance;
  sycl::float3 hit_pos;
  int32_t tri_idx;
  sycl::float3 normal;
};

} // namespace rtrt