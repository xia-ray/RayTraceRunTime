#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "raytrace_runtime/bvh/node.h"

namespace rtrt::bvh::traverse {

struct Config {
  std::int32_t bvh_mem_capacity =
      -1; // Resident node bytes; negative means the entire tree.
};

constexpr int32_t PageCapacity(Config config, std::int32_t node_cnt) {
  if (config.bvh_mem_capacity < 0) return node_cnt;
  const auto capacity =
      static_cast<int32_t>(config.bvh_mem_capacity / sizeof(Node));
  if (!capacity) throw std::invalid_argument("Budget must fit one BVH node");
  return std::min(node_cnt, capacity);
}

} // namespace rtrt::bvh::traverse