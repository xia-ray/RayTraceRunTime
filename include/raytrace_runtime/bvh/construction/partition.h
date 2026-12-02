#pragma once

#include <cstdint>

#include "aabb.h"

namespace rtrt::bvh {

struct Partition {
  AABB l_aabb, r_aabb;
  std::int32_t mid_idx;
};

} // namespace rtrt::bvh