#pragma once

#include <optional>
#include <vector>

#include <sycl/sycl.hpp>

#include "../page.h"

namespace rtrt::bvh::traverse {

struct Plan {
  // Half-open packed node range per slot; nullopt keeps the current range.
  std::vector<std::optional<PTE>> page_swaps;
  // One flag per input stack.
  sycl::buffer<bool> active;
};

} // namespace rtrt::bvh::traverse
