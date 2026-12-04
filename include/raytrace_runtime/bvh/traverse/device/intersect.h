#pragma once

#include <limits>

#include "raytrace_runtime/bvh/construction/aabb.h"
#include "raytrace_runtime/ray.h"

namespace rtrt::bvh::traverse::device {

inline bool ValidRay(const Ray& ray) {
  bool nonzero = false;
  for (int axis = 0; axis < 3; ++axis) {
    if (!sycl::isfinite(ray.position[axis])
        || !sycl::isfinite(ray.direction[axis]))
      return false;
    nonzero = nonzero || ray.direction[axis] != 0;
  }
  return nonzero;
}

// Nearest forward ray parameter, or infinity on a miss. Zero direction
// components require an explicit slab check to avoid 0 * infinity on slab
// boundaries.
inline float RayAABBIntersect(const Ray& ray, const AABB& box) {
  float near_t = 0, far_t = std::numeric_limits<float>::infinity();
  for (int axis = 0; axis < 3; ++axis) {
    if (ray.direction[axis] == 0) {
      if (ray.position[axis] < box.lb[axis]
          || ray.position[axis] > box.ub[axis])
        return std::numeric_limits<float>::infinity();
    } else {
      const float a = (box.lb[axis] - ray.position[axis]) / ray.direction[axis];
      const float b = (box.ub[axis] - ray.position[axis]) / ray.direction[axis];
      near_t = sycl::fmax(near_t, sycl::fmin(a, b));
      far_t = sycl::fmin(far_t, sycl::fmax(a, b));
      if (near_t > far_t) return std::numeric_limits<float>::infinity();
    }
  }
  return near_t;
}
template <class Vertices, class Indices>
inline void IntersectTriangle(const Ray& ray,
                              int32_t triangle,
                              const Vertices& vertices,
                              const Indices& indices,
                              RayIntersection& hit) {
  const auto corners = indices[triangle];
  const auto a = vertices[corners.x()];
  const auto e1 = vertices[corners.y()] - a;
  const auto e2 = vertices[corners.z()] - a;
  const auto p = sycl::cross(ray.direction, e2);
  const float determinant = sycl::dot(e1, p);
  if (determinant == 0 || !sycl::isfinite(determinant)) return;
  const auto relative = ray.position - a;
  const float u = sycl::dot(relative, p) / determinant;
  if (!(u >= 0 && u <= 1)) return;
  const auto q = sycl::cross(relative, e1);
  const float v = sycl::dot(ray.direction, q) / determinant;
  if (!(v >= 0 && u + v <= 1)) return;
  const float distance = sycl::dot(e2, q) / determinant;
  if (!(distance >= 0) || !sycl::isfinite(distance)) return;
  if (distance > hit.distance
      || (distance == hit.distance && triangle >= hit.tri_idx))
    return;
  const auto normal = sycl::cross(e1, e2);
  const float scale =
      sycl::fmax(sycl::fabs(normal.x()),
                 sycl::fmax(sycl::fabs(normal.y()), sycl::fabs(normal.z())));
  if (!(scale > 0) || !sycl::isfinite(scale)) return;
  hit = { distance,
          ray.position + distance * ray.direction,
          triangle,
          sycl::normalize(normal / scale) };
}

} // namespace rtrt::bvh::traverse::device
