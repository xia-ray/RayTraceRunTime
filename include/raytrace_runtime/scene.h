#pragma once

#include <sycl/aliases.hpp>
#include <sycl/buffer.hpp>

namespace rtrt {

struct Scene {
  sycl::buffer<sycl::float3> vertices;
  sycl::buffer<sycl::int3> indices;
};

}  // namespace rtrt
