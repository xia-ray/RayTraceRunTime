#pragma once

#include <cstdint>
#include <span>

#include <sycl/buffer.hpp>
#include <sycl/queue.hpp>
#include <sycl/sycl.hpp>
#include <sycl/usm.hpp>

#include "raytrace_runtime/bvh/bvh.h"
#include "raytrace_runtime/bvh/node.h"
#include "raytrace_runtime/bvh/pool/some_pool.h"
#include "raytrace_runtime/ray.h"

namespace rtrt::bvh::traverse {

using RayIdx = std::int32_t;

struct Candidate {
  RayIdx ray_idx;
  NodeIdx node_idx;
};

class State {
 public:
  // device
  sycl::buffer<Ray> rays_;
  // shared
  sycl::buffer<Candidate> candidates_;
  sycl::buffer<RayIntersection> intersections_;

  template <SomePool Pool>
  State(std::span<const Ray> rays, const BVH<Pool>& bvh) :
      rays_(rays.begin(), rays.end()),
      candidates_(sycl::range<1>(rays.size())),
      intersections_(sycl::range<1>(rays.size())) {
    auto candidates = candidates_.get_host_access(sycl::write_only);
    auto hits = intersections_.get_host_access(sycl::write_only);
    for (size_t i = 0; i < rays.size(); ++i) {
      candidates[i] = { static_cast<RayIdx>(i), bvh.RootIdx() };
      hits[i] = { -1, sycl::float3(0), -1, sycl::float3(0) };
    }
  }
};
} // namespace rtrt::bvh::traverse
