#pragma once

#include <chrono>
#include <string>

namespace rtrt::trace {

struct Packet {
  std::string message;
  std::chrono::time_point<std::chrono::steady_clock> timestamp =
      std::chrono::steady_clock::now();
};

} // namespace rtrt::trace