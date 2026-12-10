#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "context.h"
#include "performance_counters.h"

namespace rtrt::bvh::traverse {

enum class Continuation : std::uint8_t {
  Stack,
  Frontier,
  SplitStack,
};

template <Continuation Mode, SomePool Pool>
std::size_t Compact(Context<Pool>& context,
                    std::span<const std::size_t> active,
                    PerfCounter* stats = nullptr) {
  auto& state = context.state;
  auto& output = *context.pass_output;
  std::vector<Candidate> data;
  std::vector<CandStack> stacks;
  const auto count = [&] {
    const auto old_data = state.cand_data.get_host_access(sycl::read_only);
    const auto old_stacks = state.cand_stacks.get_host_access(sycl::read_only);
    const auto visited = output.cand_visited.get_host_access(sycl::read_only);
    const auto added = output.new_cand_data.get_host_access(sycl::read_only);
    const auto tops = output.new_cand_top.get_host_access(sycl::read_only);
    const auto hits = output.hits.get_host_access(sycl::read_only);
    auto closest = context.closest.get_host_access(sycl::read_write);

    for (std::size_t i = 0; i < active.size(); ++i) {
      auto& best = closest[old_stacks[active[i]].ray_idx];
      const auto hit = hits[i];
      if (hit.distance < best.distance
          || (hit.distance == best.distance && hit.tri_idx < best.tri_idx))
        best = hit;
    }

    std::size_t job = 0;
    for (std::size_t i = 0; i < old_stacks.size(); ++i) {
      const auto stack = old_stacks[i];
      auto first = data.size();
      const bool ran = job < active.size() && active[job] == i;
      const auto push = [&](Candidate candidate) {
        if (candidate.t_near > closest[stack.ray_idx].distance) return;
        if (data.size() == std::numeric_limits<CandIdx>::max())
          throw std::length_error("Too many pending candidates");
        const auto index = static_cast<CandIdx>(data.size());
        data.push_back(candidate);
        if constexpr (Mode == Continuation::Frontier)
          stacks.push_back({ stack.ray_idx, index, index });
      };
      const auto finish_stack = [&] {
        if (data.size() == first) return;
        stacks.push_back({ stack.ray_idx,
                           static_cast<CandIdx>(first),
                           static_cast<CandIdx>(data.size() - 1) });
        first = data.size();
      };
      for (std::size_t j = stack.bottom; j <= stack.top; ++j)
        if (!ran || !visited[j]) push(old_data[j]);
      if constexpr (Mode == Continuation::SplitStack) finish_stack();
      if (ran) {
        const auto start = data.size();
        for (auto j = tops[job]; j != device::kNoCandSlot; j = added[job][j].next)
          push(added[job][j].Get());
        // The linked stack is visited from the top. Store it bottom first.
        std::reverse(data.begin() + start, data.end());
        ++job;
      }
      if constexpr (Mode != Continuation::Frontier) finish_stack();
    }
    return stacks.size();
  }();
  if (stats) {
    stats->completed_rays = state.ray_count;
    if (count) {
      std::vector<bool> pending_rays(state.ray_count);
      for (const auto& stack : stacks) {
        if (pending_rays[stack.ray_idx]) continue;
        pending_rays[stack.ray_idx] = true;
        --stats->completed_rays;
      }
    }
  }
  if (count) {
    state.cand_data = sycl::buffer<Candidate>(data.begin(), data.end());
    state.cand_stacks = sycl::buffer<CandStack>(stacks.begin(), stacks.end());
  }
  return count;
}

} // namespace rtrt::bvh::traverse
