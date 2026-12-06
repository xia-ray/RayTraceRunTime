#pragma once

#include <chrono>
#include <filesystem>
#include <fstream>
#include <locale>
#include <string_view>

#include "raytrace_runtime/trace/packet.h"

namespace rtrt::trace {

// Writes trace packets from one host thread as Chrome Trace Event JSON.
class PerfettoLogger {
 public:
  explicit PerfettoLogger(const std::filesystem::path& path) :
      file_(path, std::ios::binary) {
    file_.imbue(std::locale::classic());
    file_ << "{\"traceEvents\":[";
    if (!file_) throw std::ios_base::failure("Cannot open Perfetto trace");
  }

  ~PerfettoLogger() noexcept {
    try {
      Finish();
    } catch (...) {
      // Call Finish explicitly to report a write failure.
    }
  }

  void operator()(const Packet& packet) noexcept {
    if (!file_.is_open() || failed_) return;
    try {
      WriteEvent(packet);
      failed_ = !file_;
    } catch (...) { failed_ = true; }
  }

  void Finish() {
    if (!file_.is_open()) return;
    file_ << "\n]}\n";
    file_.close();
    if (failed_ || !file_)
      throw std::ios_base::failure("Cannot write Perfetto trace");
  }

 private:
  void WriteEvent(const Packet& packet) {
    std::string_view name = "log";
    std::string_view message = packet.message;
    char phase = 'I';
    // Procedure packets use "[name]: message" for both scopes and messages.
    if (message.starts_with('[')) {
      if (const auto end = message.find("]: "); end != std::string_view::npos) {
        name = message.substr(1, end - 1);
        message.remove_prefix(end + 3);
        if (message == "begin") phase = 'B';
        else if (message == "end") phase = 'E';
      }
    }

    const auto timestamp =
        std::chrono::duration_cast<std::chrono::microseconds>(packet.timestamp
                                                              - start_)
            .count();
    if (has_events_) file_ << ',';
    has_events_ = true;
    file_ << "\n{\"pid\":1,\"tid\":1,\"cat\":\"raytrace_runtime\",\"ts\":"
          << timestamp << ",\"ph\":\"" << phase << "\",\"name\":";
    WriteQuoted(name);
    if (phase == 'I') {
      file_ << ",\"s\":\"t\",\"args\":{\"message\":";
      WriteQuoted(message);
      file_ << '}';
    }
    file_ << '}';
  }

  void WriteQuoted(std::string_view value) {
    constexpr std::string_view hex = "0123456789abcdef";
    file_.put('"');
    for (const unsigned char byte : value) {
      if (byte == '"' || byte == '\\')
        file_.put('\\').put(static_cast<char>(byte));
      else if (byte < 0x20)
        file_ << "\\u00" << hex[byte >> 4] << hex[byte & 0xf];
      else file_.put(static_cast<char>(byte));
    }
    file_.put('"');
  }

  std::ofstream file_;
  std::chrono::steady_clock::time_point start_ =
      std::chrono::steady_clock::now();
  bool has_events_ = false;
  bool failed_ = false;
};

}  // namespace rtrt::trace
