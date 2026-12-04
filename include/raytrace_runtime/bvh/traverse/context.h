#pragma once

#include <optional>

#include <sycl/aliases.hpp>
#include <sycl/buffer.hpp>

#include "device/pass_output.h"
#include "raytrace_runtime/bvh/pool/some_pool.h"
#include "raytrace_runtime/bvh/traverse/state.h"
#include "raytrace_runtime/ray.h"
#include "raytrace_runtime/scene.h"

namespace rtrt::bvh::traverse {

template <SomePool Pool>
struct Context {
  const Scene& scene;
  sycl::buffer<Ray> rays;
  sycl::buffer<RayIntersection> closest;
  State<Pool> state;
  std::optional<device::PassOutput> pass_output;
  sycl::queue& queue;
};

} // namespace rtrt::bvh::traverse
