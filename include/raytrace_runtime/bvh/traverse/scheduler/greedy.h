#pragma once

#include <algorithm>
#include <vector>

#include "some_scheduler.h"

namespace rtrt::bvh::traverse {

class GreedyScheduler {
 public:
  template <SomePool Pool>
  Plan Schedule(const State<Pool>& state) {
    auto input = state.cand_data;
    auto work = state.cand_stacks;
    auto table = state.page_table;
    const auto candidates = input.get_host_access(sycl::read_only);
    const auto stacks = work.get_host_access(sycl::read_only);
    const auto resident = table.get_host_access(sycl::read_only);
    struct Request {
      std::size_t page;
      std::size_t rays = 0;
      std::size_t slot;
    };
    const auto slot_count = state.pages.size();
    std::vector<Request> requests;
    const auto node_count = state.bvh.NodeCnt();
    const auto capacity = state.page_capacity;
    const auto page_count = 1 + (node_count - 1) / capacity;
    const auto page_range = [&](std::size_t page) {
      const auto first = static_cast<NodeIdx>(page) * capacity;
      return PTE{ first, first + std::min(capacity, node_count - first) };
    };
    for (std::size_t page = 0; page < static_cast<std::size_t>(page_count);
         ++page)
      requests.push_back({ page, 0, slot_count });
    for (std::size_t slot = 0; slot < slot_count; ++slot) {
      const auto entry = resident[slot];
      const auto page = entry.node_st / capacity;
      const auto expected = page_range(page);
      if (entry.node_st == expected.node_st
          && entry.node_ed == expected.node_ed)
        requests[page].slot = slot;
    }

    const auto requested_page = [&](std::size_t i) {
      return candidates[stacks[i].top].node_idx / state.page_capacity;
    };
    // Count each ray once per requested page, independent of stack order.
    std::vector<std::pair<std::size_t, RayIdx>> requests_by_ray;
    requests_by_ray.reserve(stacks.size());
    for (std::size_t i = 0; i < stacks.size(); ++i)
      requests_by_ray.emplace_back(requested_page(i), stacks[i].ray_idx);
    std::sort(requests_by_ray.begin(), requests_by_ray.end());
    const auto unique_end =
        std::unique(requests_by_ray.begin(), requests_by_ray.end());
    for (auto it = requests_by_ray.begin(); it != unique_end; ++it)
      ++requests[it->first].rays;

    const auto count = std::min(slot_count, requests.size());
    std::partial_sort(requests.begin(),
                      requests.begin() + count,
                      requests.end(),
                      [&](const Request& a, const Request& b) {
                        if (a.rays != b.rays) return a.rays > b.rays;
                        if ((a.slot < slot_count) != (b.slot < slot_count))
                          return a.slot < slot_count;
                        return a.page < b.page;
                      });

    Plan plan{ {}, sycl::buffer<bool>(sycl::range<1>{ stacks.size() }) };
    plan.page_swaps.resize(slot_count);
    std::vector<bool> selected(requests.size()), keep(slot_count);
    for (std::size_t i = 0; i < count && requests[i].rays; ++i) {
      const auto request = requests[i];
      selected[request.page] = true;
      if (request.slot < slot_count) keep[request.slot] = true;
    }
    std::size_t slot = 0;
    for (std::size_t i = 0; i < count && requests[i].rays; ++i) {
      const auto request = requests[i];
      if (request.slot < slot_count) continue;
      while (keep[slot]) ++slot;
      plan.page_swaps[slot++] = page_range(request.page);
    }
    auto active = plan.active.get_host_access(sycl::write_only);
    for (std::size_t i = 0; i < stacks.size(); ++i)
      active[i] = selected[requested_page(i)];
    return plan;
  }
};

} // namespace rtrt::bvh::traverse
