#pragma once

#include <optional>
#include <span>
#include <vector>

#include <sycl/sycl.hpp>

#include "raytrace_runtime/bvh/node.h"

namespace rtrt::bvh::traverse {

struct Plan {
  // One optional replacement per slot; nullopt keeps the current page.
  std::vector<std::optional<std::span<const Node>>> page_swaps;
  // One flag per input stack.
  sycl::buffer<bool> active;
};

} // namespace rtrt::bvh::traverse
