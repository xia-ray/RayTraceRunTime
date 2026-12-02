#pragma once

#include <algorithm>
#include <limits>

#include <sycl/access/access.hpp>
#include <sycl/accessor.hpp>
#include <sycl/property_list.hpp>
#include <sycl/sycl.hpp>

#include "raytrace_runtime/bvh/bvh.h"
#include "raytrace_runtime/bvh/page.h"
#include "raytrace_runtime/bvh/pool/some_pool.h"
#include "raytrace_runtime/bvh/traverse/config.h"
#include "raytrace_runtime/bvh/traverse/state.h"
#include "some_mem_scheduler.h"

namespace rtrt::bvh::traverse {

template <Config kConfig = {}>
class GreedyScheduler {
 public:
  template <SomePool Pool>
  GreedyScheduler(const BVH<Pool>& bvh) : node_cnt_(bvh.NodeCnt()) {
  }

  PageIdx SelectNextPage(State& state) {
    sycl::host_accessor<Candidate, 1, sycl::access_mode::read> candidates{
      state.candidates_
    };
    const int32_t capacity = kConfig.PageCapacity(node_cnt_);
    const int32_t pages = 1 + (node_cnt_ - 1) / capacity;
    std::vector<int32_t> page_request_cnt(pages), last_ray(pages, -1);
    // CPU compaction preserves the input ordering by ray.
    for (const Candidate& candidate : candidates) {
      const auto page = NodePageLoc(candidate.node_idx, capacity);
      if (last_ray[page] != candidate.ray_idx) {
        last_ray[page] = candidate.ray_idx;
        ++page_request_cnt[page];
      }
    }
    return std::max_element(page_request_cnt.begin(), page_request_cnt.end())
         - page_request_cnt.begin();
  }

 private:
  std::int32_t node_cnt_;
};

static_assert(SomeMemScheduler<GreedyScheduler<>>);

}  // namespace rtrt::bvh::traverse