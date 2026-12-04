#pragma once

#include <concepts>

#include "../state.h"
#include "plan.h"

namespace rtrt::bvh::traverse {

template <typename T, typename Pool>
concept SomeScheduler =
    SomePool<Pool> && requires(T& scheduler, const State<Pool>& state) {
      { scheduler.Schedule(state) } -> std::same_as<Plan>;
    };

} // namespace rtrt::bvh::traverse
