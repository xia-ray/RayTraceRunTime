#pragma once

#include <concepts>

#include "../state.h"
#include "plan.h"

namespace rtrt::bvh::traverse {

template <typename T>
concept SomeScheduler = requires(T& scheduler, const State& state) {
  { scheduler.Schedule(state) } -> std::same_as<Plan>;
};

} // namespace rtrt::bvh::traverse
