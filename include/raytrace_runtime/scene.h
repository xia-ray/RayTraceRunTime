#pragma once

#include <vector>

#include <sycl/sycl.hpp>

namespace rtrt {

struct Scene {
  std::vector<sycl::float3> vertices;
  std::vector<sycl::int3> indices;
};

}  // namespace rtrt
