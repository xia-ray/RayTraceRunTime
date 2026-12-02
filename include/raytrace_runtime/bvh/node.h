#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

namespace rtrt::bvh {

using NodeIdx = std::int32_t;

struct Node {
  sycl::float3 lb;
  union {
    std::int32_t tri_st;
    NodeIdx child_st;
  };
  sycl::float3 ub;
  std::int32_t tri_cnt;
};

} // namespace rtrt::bvh