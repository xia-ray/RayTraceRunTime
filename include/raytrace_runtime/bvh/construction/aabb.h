#pragma once

#include <limits>
#include <span>

#include <sycl/sycl.hpp>

namespace rtrt::bvh {

struct AABB {
  sycl::float3 lb{ std::numeric_limits<float>::max() };
  sycl::float3 ub{ std::numeric_limits<float>::lowest() };

  static inline AABB FromVertices(std::span<const sycl::float3> vertices) {
    AABB aabb{};
    for (const sycl::float3& vertex : vertices) {
      for (int i = 0; i < 3; ++i) {
        aabb.lb[i] = std::min(aabb.lb[i], vertex[i]);
        aabb.ub[i] = std::max(aabb.ub[i], vertex[i]);
      }
    }
    return aabb;
  }
  static inline float SurfaceArea(const AABB& aabb) {
    auto delta = aabb.ub - aabb.lb;
    return 2
         * (delta.x() * delta.y() + delta.x() * delta.z()
            + delta.y() * delta.z());
  }
};

} // namespace rtrt::bvh