#pragma once

#include "raytrace_runtime/bvh/page.h"
#include "raytrace_runtime/bvh/traverse/state.h"

namespace rtrt::bvh::traverse {

template <typename T>
concept SomeMemScheduler = requires(T scheduler, State& state) {
  { scheduler.SelectNextPage(state) } -> std::same_as<PageIdx>;
};

} // namespace rtrt::bvh::traverse