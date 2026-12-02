#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

#include "raytrace_runtime/bvh/construction/partition.h"
#include "raytrace_runtime/scene.h"

namespace rtrt::bvh {

template <std::int32_t kBinCnt>
Partition BinnedSAH(std::span<const sycl::float3> vertices,
                    std::span<sycl::int3> triangles) {
  static_assert(kBinCnt >= 2);
  auto bounds = [&](sycl::int3 corners) {
    const std::array points{ vertices[corners[0]],
                             vertices[corners[1]],
                             vertices[corners[2]] };
    return AABB::FromVertices(points);
  };
  auto extend = [](AABB& a, const AABB& b) {
    a.lb = sycl::fmin(a.lb, b.lb);
    a.ub = sycl::fmax(a.ub, b.ub);
  };
  AABB centers;
  for (auto corners : triangles) {
    auto box = bounds(corners);
    auto center = box.lb * .5f + box.ub * .5f;
    extend(centers, { center, center });
  }
  float best = std::numeric_limits<float>::infinity();
  int best_axis = -1, best_bin = 0;
  auto bin = [&](const AABB& box, int axis) {
    double pos = (double(box.lb[axis]) + box.ub[axis]) * .5;
    double extent = double(centers.ub[axis]) - centers.lb[axis];
    return std::clamp(
        int(std::clamp((pos - centers.lb[axis]) / extent, 0., 1.) * kBinCnt),
        0,
        kBinCnt - 1);
  };
  for (int axis = 0; axis < 3; ++axis) {
    if (centers.ub[axis] <= centers.lb[axis]) continue;
    std::array<AABB, kBinCnt> boxes;
    std::array<int, kBinCnt> counts{};
    for (auto corners : triangles) {
      auto box = bounds(corners);
      auto b = bin(box, axis);
      ++counts[b];
      extend(boxes[b], box);
    }
    for (int split = 1; split < kBinCnt; ++split) {
      AABB left, right;
      int nleft = 0;
      for (int b = 0; b < kBinCnt; ++b) {
        if (!counts[b]) continue;
        extend(b < split ? left : right, boxes[b]);
        if (b < split) nleft += counts[b];
      }
      if (!nleft || nleft == triangles.size()) continue;
      float cost = nleft * AABB::SurfaceArea(left)
                 + (triangles.size() - nleft) * AABB::SurfaceArea(right);
      if (cost < best) {
        best = cost;
        best_axis = axis;
        best_bin = split;
      }
    }
  }
  auto mid = triangles.begin() + triangles.size() / 2;
  if (best_axis >= 0)
    mid = std::partition(
        triangles.begin(), triangles.end(), [&](sycl::int3 corners) {
          return bin(bounds(corners), best_axis) < best_bin;
        });
  Partition result{};
  result.mid_idx = static_cast<int32_t>(mid - triangles.begin());
  for (auto it = triangles.begin(); it != triangles.end(); ++it)
    extend(it < mid ? result.l_aabb : result.r_aabb, bounds(*it));
  return result;
}
} // namespace rtrt::bvh
