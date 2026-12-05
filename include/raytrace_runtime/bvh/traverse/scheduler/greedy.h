#pragma once

#include <algorithm>
#include <vector>

#include "some_scheduler.h"

namespace rtrt::bvh::traverse {

class GreedyScheduler {
 public:
  template <SomePool Pool>
  Plan Schedule(const State<Pool>& state) {
    const auto node_count = state.bvh.NodeCnt();
    const auto capacity = state.page_capacity;
    return ScheduleRanges(
        state,
        1 + (node_count - 1) / capacity,
        [&](std::size_t page) {
          const auto first = static_cast<NodeIdx>(page) * capacity;
          return PTE{ first, first + std::min(capacity, node_count - first) };
        },
        [capacity](NodeIdx node) {
          return static_cast<std::size_t>(node / capacity);
        });
  }

  // Rank ranges from a layout supplied by the caller.
  template <SomePool Pool, typename Range, typename Locate>
  static Plan ScheduleRanges(const State<Pool>& state,
                             std::size_t page_count,
                             Range page_range,
                             Locate locate) {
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
    for (std::size_t page = 0; page < page_count; ++page)
      requests.push_back({ page, 0, slot_count });
    for (std::size_t slot = 0; slot < slot_count; ++slot) {
      const auto entry = resident[slot];
      if (entry.node_st == entry.node_ed) continue;
      const auto page = locate(entry.node_st);
      const auto expected = page_range(page);
      if (entry.node_st == expected.node_st
          && entry.node_ed == expected.node_ed)
        requests[page].slot = slot;
    }

    // Count each ray once per requested page, independent of stack order.
    std::vector<std::pair<std::size_t, RayIdx>> requests_by_ray;
    std::vector<std::size_t> stack_pages;
    requests_by_ray.reserve(stacks.size());
    stack_pages.reserve(stacks.size());
    for (std::size_t i = 0; i < stacks.size(); ++i) {
      const auto page = locate(candidates[stacks[i].top].node_idx);
      stack_pages.push_back(page);
      requests_by_ray.emplace_back(page, stacks[i].ray_idx);
    }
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
      active[i] = selected[stack_pages[i]];
    return plan;
  }
};

} // namespace rtrt::bvh::traverse
