#pragma once

#include <concepts>
#include <type_traits>
#include <utility>

#include "packet.h"

namespace rtrt::trace {

template <typename Logger>
concept SomeLogger = requires(Logger& logger, Packet packet) {
  { logger(std::move(packet)) } noexcept -> std::same_as<void>;
};

/**
 * Hits, misses (per pass)
 */
template <typename Logger>
concept EnablePerfCnt =
    SomeLogger<Logger> && (!requires {
      typename std::bool_constant<std::remove_cvref_t<Logger>::kPerfCnt>;
    } || std::remove_cvref_t<Logger>::kPerfCnt);
/**
 * Event timing (e.g. bvh build, traverse)
 */
template <typename Logger>
concept EnableTiming =
    SomeLogger<Logger> && (!requires {
      typename std::bool_constant<std::remove_cvref_t<Logger>::kTiming>;
    } || std::remove_cvref_t<Logger>::kTiming);
/**
 * Traversal state reported after each pass.
 */
template <typename Logger>
concept EnableTraverse =
    SomeLogger<Logger> && (!requires {
      typename std::bool_constant<std::remove_cvref_t<Logger>::kTraverse>;
    } || std::remove_cvref_t<Logger>::kTraverse);

template <typename Logger, typename Event>
concept HandlesPacket = requires(Logger& logger, Event event) {
  { logger(std::move(event)) } noexcept -> std::same_as<void>;
};

struct NullLogger {
  static constexpr bool kPerfCnt = false;
  static constexpr bool kTiming = false;
  static constexpr bool kTraverse = false;
  void operator()(Packet) const noexcept {
  }
};

} // namespace rtrt::trace
