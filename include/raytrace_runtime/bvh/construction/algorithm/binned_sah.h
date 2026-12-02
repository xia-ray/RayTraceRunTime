#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

#include "raytrace_runtime/bvh/construction/partition.h"
#include "raytrace_runtime/scene.h"

namespace rtrt::bvh {

template <std::int32_t kBinCnt>
Partition BinnedSAH(std::int32_t tri_st,
                    std::int32_t tri_ed,
                    const Scene& scene,
                    std::span<int32_t> ids) {
  static_assert(kBinCnt >= 2);
  auto bounds = [&](int32_t id) {
    const auto corners = scene.indices[id];
    const std::array points{ scene.vertices[corners[0]],
                             scene.vertices[corners[1]],
                             scene.vertices[corners[2]] };
    return AABB::FromVertices(points);
  };
  auto extend = [](AABB& a, const AABB& b) {
    a.lb = sycl::fmin(a.lb, b.lb);
    a.ub = sycl::fmax(a.ub, b.ub);
  };
  auto range = ids.subspan(tri_st, tri_ed - tri_st);
  AABB centers;
  for (auto id : range) {
    auto box = bounds(id);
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
    for (auto id : range) {
      auto box = bounds(id);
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
      if (!nleft || nleft == range.size()) continue;
      float cost = nleft * AABB::SurfaceArea(left)
                 + (range.size() - nleft) * AABB::SurfaceArea(right);
      if (cost < best) {
        best = cost;
        best_axis = axis;
        best_bin = split;
      }
    }
  }
  auto mid = range.begin() + range.size() / 2;
  if (best_axis >= 0)
    mid = std::partition(range.begin(), range.end(), [&](int32_t id) {
      return bin(bounds(id), best_axis) < best_bin;
    });
  Partition result{};
  result.mid_idx = tri_st + static_cast<int32_t>(mid - range.begin());
  for (auto it = range.begin(); it != range.end(); ++it)
    extend(it < mid ? result.l_aabb : result.r_aabb, bounds(*it));
  return result;
}
} // namespace rtrt::bvh
