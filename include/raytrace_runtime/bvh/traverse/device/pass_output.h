#pragma once

#include <sycl/sycl.hpp>

#include "wrappers.h"
#include "raytrace_runtime/ray.h"

namespace rtrt::bvh::traverse::device {

struct PassOutput {
  sycl::buffer<bool> cand_visited;
  sycl::buffer<CandSlot, 2> new_cand_data;
  sycl::buffer<CandIdx> new_cand_top;
  sycl::buffer<RayIntersection> hits;
};

} // namespace rtrt::bvh::traverse::device
