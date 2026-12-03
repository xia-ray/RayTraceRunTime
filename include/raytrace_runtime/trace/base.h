#pragma once

#include <format>
#include <utility>

#include "packet.h"
#include "some_logger.h"

namespace rtrt::trace {

template <SomeLogger Logger = NullLogger>
class Base {
 protected:
  Base(Logger& logger) : logger_(logger) {
  }

  template <typename... Args>
  void Log(std::format_string<Args...> format, Args&&... args) {
    logger_(Packet{ std::format(format, std::forward<Args>(args)...) });
  }

 private:
  Logger& logger_;
};

} // namespace rtrt::trace
