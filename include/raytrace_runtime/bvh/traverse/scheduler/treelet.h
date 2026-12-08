#pragma once

#include <algorithm>
#include <stdexcept>

#include "greedy.h"

namespace rtrt::bvh::traverse {

class TreeletScheduler {
 public:
  template <SomePool Pool>
  requires requires(const typename Pool::PackedPool& packed) {
    { packed.TreeletBoundaries() } -> std::same_as<std::span<const NodeIdx>>;
  }
  Plan Schedule(const State& state, const BVH<Pool>& bvh) {
    const auto boundaries = bvh.Packed().TreeletBoundaries();
    for (std::size_t i = 1; i < boundaries.size(); ++i)
      if (boundaries[i] - boundaries[i - 1] > state.page_capacity)
        throw std::invalid_argument("Treelet exceeds device slot capacity");

    return GreedyScheduler::ScheduleRanges(
        state,
        boundaries.size() - 1,
        [boundaries](std::size_t i) {
          return PTE{ boundaries[i], boundaries[i + 1] };
        },
        [boundaries](NodeIdx node) {
          const auto end = std::ranges::upper_bound(boundaries, node);
          return static_cast<std::size_t>(end - boundaries.begin() - 1);
        });
  }
};

} // namespace rtrt::bvh::traverse
