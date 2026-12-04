#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include <sycl/sycl.hpp>

#include "page.h"
#include "raytrace_runtime/bvh/node.h"

namespace rtrt::bvh::traverse {

using RayIdx = std::uint32_t;

struct Candidate {
  NodeIdx node_idx;
  float t_near;
};

using CandIdx = std::uint32_t;

struct CandStack {
  RayIdx ray_idx;
  // inclusive ranges
  CandIdx bottom, top;
};

/**
 * Intermediate traversal state.
 */
struct State {
  sycl::buffer<Candidate> cand_data;
  sycl::buffer<CandStack> cand_stacks;
  std::vector<Page> pages;
  PageTable page_table;
  std::span<const std::span<const Node>> page_ranges;
  NodeIdx page_capacity;
  std::size_t ray_count;
};

}  // namespace rtrt::bvh::traverse
