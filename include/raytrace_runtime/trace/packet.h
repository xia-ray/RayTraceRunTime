#pragma once

#include <chrono>
#include <format>
#include <string>

#include "raytrace_runtime/bvh/traverse/performance_counters.h"

namespace rtrt::bvh::traverse {
struct State;
}

namespace rtrt::trace {

struct Packet {
  std::string message;
  std::chrono::time_point<std::chrono::steady_clock> timestamp =
      std::chrono::steady_clock::now();
};

struct BeginEventPacket {
  std::string event;
  std::chrono::time_point<std::chrono::steady_clock> timestamp =
      std::chrono::steady_clock::now();
  operator Packet() const {
    return Packet{ std::format("[begin] {}", event), timestamp };
  }
};

struct EndEventPacket {
  std::string event;
  std::chrono::time_point<std::chrono::steady_clock> timestamp =
      std::chrono::steady_clock::now();
  operator Packet() const {
    return Packet{ std::format("[end] {}", event), timestamp };
  }
};

struct PerfCntPacket {
  bvh::traverse::PerfCounter perf_cnt;
  std::chrono::time_point<std::chrono::steady_clock> timestamp =
      std::chrono::steady_clock::now();
  operator Packet() const {
    return Packet{
      std::format("[perf counter] hits={} misses={} hit_rate={:.6f} "
                  "candidate_stacks={} active_stacks={} active_percent={:.3f} "
                  "completed_rays={} total_rays={} complete_percent={:.3f} "
                  "elapsed_ms={:.3f} pass_ms={:.3f} schedule_ms={:.3f} "
                  "load_pages_ms={:.3f} device_pass_ms={:.3f} compact_ms={:.3f}",
                  perf_cnt.hits,
                  perf_cnt.misses,
                  perf_cnt.HitRate(),
                  perf_cnt.candidate_stacks,
                  perf_cnt.active_stacks,
                  perf_cnt.ActivePercent(),
                  perf_cnt.completed_rays,
                  perf_cnt.total_rays,
                  perf_cnt.CompletePercent(),
                  perf_cnt.elapsed_ms,
                  perf_cnt.pass_ms,
                  perf_cnt.schedule_ms,
                  perf_cnt.load_pages_ms,
                  perf_cnt.device_pass_ms,
                  perf_cnt.compact_ms),
      timestamp
    };
  }
};

struct TraversePacket {
  // Borrowed for the duration of the logger callback.
  const bvh::traverse::State& state;
  std::chrono::steady_clock::time_point timestamp =
      std::chrono::steady_clock::now();

  operator Packet() const {
    return Packet{ "[traverse state] ...", timestamp };
  }
};

} // namespace rtrt::trace
