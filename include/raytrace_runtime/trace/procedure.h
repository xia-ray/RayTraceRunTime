#pragma once

#include <format>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>

#include "packet.h"
#include "some_logger.h"

namespace rtrt::trace {

/**
 * Logs the execution of a block of code.
 *
 * Use this class like:
 * ```
 * {
 *   trace::Procedure proc_logger{"some function", logger_impl};
 * }
 * ```
 */
template <SomeLogger Logger>
class Procedure {
 public:
  Procedure(std::string_view name, Logger& logger) :
      logger_(logger),
      name_(name),
      end_message_(std::format("[{}]: end", name_)) {
    Log("begin");
  }

  Procedure(const Procedure&) = delete;
  Procedure(Procedure&&) = delete;
  Procedure& operator=(const Procedure&) = delete;
  Procedure& operator=(Procedure&&) = delete;
  ~Procedure() noexcept {
    logger_(Packet{ std::move(end_message_) });
  }

  template <typename... Args>
  void Log(std::format_string<Args...> format, Args&&... args) {
    auto message = std::format("[{}]: ", name_);
    std::format_to(
        std::back_inserter(message), format, std::forward<Args>(args)...);
    logger_(Packet{ std::move(message) });
  }

  Procedure Step(std::string_view step_name) const {
    return Procedure{ std::format("{}.{}", name_, step_name), logger_ };
  }

 private:
  Logger& logger_;
  std::string name_;
  std::string end_message_;
};

}  // namespace rtrt::trace
