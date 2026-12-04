#pragma once

#include <optional>

#include <sycl/aliases.hpp>
#include <sycl/buffer.hpp>

#include "device/pass_output.h"
#include "raytrace_runtime/bvh/bvh.h"
#include "raytrace_runtime/bvh/pool/some_pool.h"
#include "raytrace_runtime/bvh/traverse/state.h"
#include "raytrace_runtime/ray.h"
#include "raytrace_runtime/scene.h"
#include "scheduler/plan.h"

namespace rtrt::bvh::traverse {

template <SomePool Pool>
struct Context {
  const Scene& scene;
  const BVH<Pool>& bvh;
  sycl::buffer<Ray> rays;
  sycl::buffer<RayIntersection> closest;
  State state;
  std::optional<Plan> plan;
  std::optional<device::PassOutput> pass_output;
  sycl::queue& queue;
};

} // namespace rtrt::bvh::traverse
