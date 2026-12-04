#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "raytrace_runtime/bvh/node.h"

namespace rtrt::bvh::traverse {

struct Config {
  std::int32_t page_size = -1; // Bytes per page; -1 fits the entire tree.
  std::int32_t max_page_count =
      -1; // -1 sizes slots to fit the whole packed tree.
};

constexpr int32_t PageCapacity(Config config, std::int32_t node_cnt) {
  if (config.max_page_count < -1 || config.max_page_count == 0
      || config.page_size < -1)
    throw std::invalid_argument("Invalid paging configuration");
  if (config.page_size == -1) return node_cnt;
  const auto capacity = static_cast<int32_t>(config.page_size / sizeof(Node));
  if (!capacity) throw std::invalid_argument("A page must fit one BVH node");
  return std::min(node_cnt, capacity);
}

} // namespace rtrt::bvh::traverse
