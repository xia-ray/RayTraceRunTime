#pragma once

#include <cstdint>

namespace rtrt::bvh::traverse {

struct PerfCounter {
  std::uint64_t hits = 0, misses = 0;
  // Stack counts are taken before traversal. Ray completion is cumulative
  // after compaction and counts each ray once, including rays that miss.
  std::uint64_t candidate_stacks = 0, active_stacks = 0;
  std::uint64_t total_rays = 0, completed_rays = 0;
  double elapsed_ms = 0, pass_ms = 0;
  double schedule_ms = 0, load_pages_ms = 0, device_pass_ms = 0, compact_ms = 0;

  double HitRate() const {
    const auto lookups = static_cast<double>(hits) + misses;
    return lookups ? hits / lookups : 0.0;
  }

  double ActivePercent() const {
    return candidate_stacks ? 100.0 * active_stacks / candidate_stacks : 0.0;
  }

  double CompletePercent() const {
    return total_rays ? 100.0 * completed_rays / total_rays : 0.0;
  }
};

} // namespace rtrt::bvh::traverse
