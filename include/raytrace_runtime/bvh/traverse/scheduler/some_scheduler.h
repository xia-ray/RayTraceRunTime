#pragma once

#include <concepts>

#include "../state.h"
#include "plan.h"
#include "raytrace_runtime/bvh/bvh.h"

namespace rtrt::bvh::traverse {

template <typename T, typename Pool>
concept SomeScheduler =
    SomePool<Pool>
    && requires(T& scheduler, const State& state, const BVH<Pool>& bvh) {
         { scheduler.Schedule(state, bvh) } -> std::same_as<Plan>;
       };

} // namespace rtrt::bvh::traverse
