#pragma once

#include <sycl/sycl.hpp>

#include "../state.h"
#include "raytrace_runtime/ray.h"

namespace rtrt::bvh::traverse::device {

struct PassOutput {
  sycl::buffer<bool> cand_visited;
  sycl::buffer<Candidate, 2> new_cand_data;
  sycl::buffer<CandIdx> new_cand_cnt;
  sycl::buffer<RayIntersection> hits;
};

} // namespace rtrt::bvh::traverse::device
