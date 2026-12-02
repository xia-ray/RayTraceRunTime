#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "../node.h"
namespace rtrt::bvh::traverse {

struct Config {
  std::int32_t bvh_mem_capacity =
      -1; // Resident node bytes; negative means the entire tree.

  int32_t PageCapacity(int32_t nodes) const {
    if (bvh_mem_capacity < 0) return nodes;
    const auto capacity = static_cast<int32_t>(bvh_mem_capacity / sizeof(Node));
    if (!capacity) throw std::invalid_argument("Budget must fit one BVH node");
    return std::min(nodes, capacity);
  }
};

} // namespace rtrt::bvh::traverse