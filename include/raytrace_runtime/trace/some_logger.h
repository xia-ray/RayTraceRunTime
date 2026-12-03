#pragma once

#include <concepts>
#include <utility>

#include "packet.h"

namespace rtrt::trace {

template <typename Logger>
concept SomeLogger = requires(Logger& logger, Packet packet) {
  { logger(std::move(packet)) } noexcept -> std::same_as<void>;
};

struct NullLogger {
  void operator()(Packet) const noexcept {
  }
};

} // namespace rtrt::trace
