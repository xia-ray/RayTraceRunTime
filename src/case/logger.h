#pragma once

#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <span>
#include <stdexcept>
#include <string_view>

#include "raytrace_runtime/bvh/traverse/state.h"
#include "raytrace_runtime/ray.h"
#include "raytrace_runtime/trace/packet.h"

template <bool PerfettoTrace = false,
          bool PerfCounters = false,
          bool Traverse = false,
          bool Clog = false>
class Logger {
 public:
  static constexpr bool kTiming = PerfettoTrace || Clog;
  static constexpr bool kPerfCnt = PerfCounters;
  static constexpr bool kTraverse = Traverse;

  struct OutputPaths {
    std::filesystem::path perfetto;
    std::filesystem::path counters;
    std::filesystem::path traverse;
  };

  // Each enabled output appends its suffix to the supplied path prefix.
  Logger(const std::filesystem::path& prefix,
         const std::filesystem::path& scene_dir) :
      Logger(
          OutputPaths{ std::filesystem::path(prefix).concat(".perfetto.json"),
                       std::filesystem::path(prefix).concat(".counters.csv"),
                       std::filesystem::path(prefix).concat(".traverse.json") },
          scene_dir) {
  }

  Logger(const OutputPaths& paths, const std::filesystem::path& scene_dir) {
    if constexpr (PerfettoTrace) {
      perfetto_.open(paths.perfetto, std::ios::binary);
      perfetto_.imbue(std::locale::classic());
      perfetto_ << "{\"traceEvents\":[";
      if (!perfetto_)
        throw std::ios_base::failure("Cannot open Perfetto trace");
    }
    if constexpr (PerfCounters) {
      counters_.open(paths.counters);
      counters_.imbue(std::locale::classic());
      counters_ << std::setprecision(12);
      counters_ << "pass,bvh_hits,bvh_misses,bvh_hit_rate,candidate_stacks,"
                   "active_stacks,active_percent,completed_rays,total_rays,"
                   "complete_percent,elapsed_ms,pass_ms,schedule_ms,"
                   "load_pages_ms,device_pass_ms,compact_ms\n";
      if (!counters_)
        throw std::ios_base::failure("Cannot open performance counter CSV");
    }
    if constexpr (Traverse) {
      static_assert(std::endian::native == std::endian::little);
      static_assert(sizeof(float) == 4
                    && std::numeric_limits<float>::is_iec559);
      trace_index_ = paths.traverse;
      scene_dir_ = scene_dir;
      traverse_.open(TracePath(".passes.bin"), std::ios::binary);
      if (!traverse_)
        throw std::ios_base::failure("Cannot open traversal state log");
    }
  }

  ~Logger() noexcept {
    try {
      Finish();
    } catch (...) {
      // Call Finish explicitly to report errors.
    }
  }

  void operator()(const rtrt::trace::Packet& packet) noexcept {
    WriteMessage(packet);
  }

  void operator()(const rtrt::trace::BeginEventPacket& packet) noexcept {
    WriteMessage(packet);
  }

  void operator()(const rtrt::trace::EndEventPacket& packet) noexcept {
    WriteMessage(packet);
  }

  void operator()(const rtrt::trace::TraversePacket& packet) noexcept {
    WriteMessage(packet);
    if constexpr (Traverse) {
      if (!traverse_.is_open() || traverse_failed_) return;
      try {
        WriteTraverseState(packet);
        traverse_failed_ = !traverse_;
      } catch (...) { traverse_failed_ = true; }
    }
  }

  void operator()(const rtrt::trace::PerfCntPacket& packet) noexcept {
    WriteMessage(packet);
    if constexpr (PerfCounters) {
      if (!counters_.is_open() || csv_failed_) return;
      try {
        const auto& stats = packet.perf_cnt;
        counters_ << ++pass_ << ',' << stats.hits << ',' << stats.misses << ','
                  << stats.HitRate() << ',' << stats.candidate_stacks << ','
                  << stats.active_stacks << ',' << stats.ActivePercent() << ','
                  << stats.completed_rays << ',' << stats.total_rays << ','
                  << stats.CompletePercent() << ',' << stats.elapsed_ms << ','
                  << stats.pass_ms << ',' << stats.schedule_ms << ','
                  << stats.load_pages_ms << ',' << stats.device_pass_ms << ','
                  << stats.compact_ms << '\n';
        csv_failed_ = !counters_;
      } catch (...) { csv_failed_ = true; }
    }
  }

  template <typename BVH>
  void LogTraversalInputs(const BVH& tree,
                          std::span<const rtrt::Ray> rays,
                          const std::filesystem::path& scene_file) {
    if constexpr (Traverse) {
      const auto bvh_path = TracePath(".bvh.bin");
      const auto rays_path = TracePath(".rays.bin");
      std::ofstream bvh_file(bvh_path, std::ios::binary);
      std::ofstream rays_file(rays_path, std::ios::binary);
      WriteRecords<std::array<std::uint32_t, 8>>(
          bvh_file, tree.NodeRange(0, tree.NodeCnt()), [](const auto& node) {
            return std::array{ Bits(node.lb.x()),
                               Bits(node.lb.y()),
                               Bits(node.lb.z()),
                               Bits(node.ub.x()),
                               Bits(node.ub.y()),
                               Bits(node.ub.z()),
                               static_cast<std::uint32_t>(node.tri_cnt < 0 ?
                                                              node.child_st :
                                                              node.tri_st),
                               static_cast<std::uint32_t>(node.tri_cnt) };
          });
      WriteRecords<std::array<float, 6>>(rays_file, rays, [](const auto& ray) {
        return std::array<float, 6>{ ray.position.x(),  ray.position.y(),
                                     ray.position.z(),  ray.direction.x(),
                                     ray.direction.y(), ray.direction.z() };
      });
      bvh_file.close();
      rays_file.close();
      if (!bvh_file || !rays_file)
        throw std::ios_base::failure(
            "Cannot write BVH or rays to traversal log");

      std::ofstream index(trace_index_, std::ios::binary);
      index.imbue(std::locale::classic());
      index << "{\"version\":1,\"scene\":";
      WritePath(index, std::filesystem::absolute(scene_dir_ / scene_file));
      index << ",\"bvh\":";
      WritePath(index, bvh_path.filename());
      index << ",\"rays\":";
      WritePath(index, rays_path.filename());
      index << ",\"passes\":";
      WritePath(index, TracePath(".passes.bin").filename());
      index << ",\"intersections\":";
      WritePath(index, TracePath(".hits.bin").filename());
      index << ",\"root\":" << tree.RootIdx() << "}\n";
      index.close();
      if (!index) throw std::ios_base::failure("Cannot write traversal index");
    }
  }

  void LogIntersections(std::span<const rtrt::RayIntersection> hits) {
    if constexpr (Traverse) {
      std::ofstream file(TracePath(".hits.bin"), std::ios::binary);
      WriteRecords<std::array<std::uint32_t, 8>>(
          file, hits, [](const auto& hit) {
            return std::array{ Bits(hit.distance),
                               Bits(hit.hit_pos.x()),
                               Bits(hit.hit_pos.y()),
                               Bits(hit.hit_pos.z()),
                               static_cast<std::uint32_t>(hit.tri_idx),
                               Bits(hit.normal.x()),
                               Bits(hit.normal.y()),
                               Bits(hit.normal.z()) };
          });
      file.close();
      if (!file)
        throw std::ios_base::failure(
            "Cannot write intersections to traversal log");
    }
  }

  // Close the outputs and report any buffered write errors.
  void Finish() {
    if constexpr (Traverse) {
      if (traverse_.is_open()) traverse_.close();
      traverse_failed_ = traverse_failed_ || !traverse_;
    }
    if constexpr (PerfCounters) {
      if (counters_.is_open()) counters_.close();
      csv_failed_ = csv_failed_ || !counters_;
    }
    if constexpr (PerfettoTrace) {
      if (perfetto_.is_open()) {
        perfetto_ << "\n]}\n";
        perfetto_.close();
        perfetto_failed_ = perfetto_failed_ || !perfetto_;
      }
      if (perfetto_failed_)
        throw std::ios_base::failure("Cannot write Perfetto trace");
    }
    if constexpr (PerfCounters) {
      if (csv_failed_)
        throw std::ios_base::failure("Cannot write performance counter CSV");
    }
    if constexpr (Traverse) {
      if (traverse_failed_)
        throw std::ios_base::failure("Cannot write traversal state log");
    }
    if constexpr (Clog) {
      std::clog.flush();
      if (clog_failed_ || !std::clog)
        throw std::ios_base::failure("Cannot write log messages to std::clog");
    }
  }

 private:
  template <typename Event>
  void WriteMessage(const Event& packet) noexcept {
    if constexpr (PerfettoTrace) WritePerfetto(packet);
    if constexpr (Clog) {
      if (clog_failed_) return;
      try {
        const rtrt::trace::Packet& text = packet;
        std::clog << text.message << '\n';
        clog_failed_ = !std::clog;
      } catch (...) { clog_failed_ = true; }
    }
  }

  std::filesystem::path TracePath(const char* extension) const {
    auto path = trace_index_;
    return path.replace_extension(extension);
  }

  static std::uint32_t Bits(float value) {
    return std::bit_cast<std::uint32_t>(value);
  }

  static void WritePath(std::ostream& stream,
                        const std::filesystem::path& path) {
    const auto utf8 = path.generic_u8string();
    WriteQuoted(stream,
                { reinterpret_cast<const char*>(utf8.data()), utf8.size() });
  }

  template <typename Record, typename Range, typename Encode>
  static void WriteRecords(std::ostream& stream,
                           const Range& range,
                           Encode encode) {
    std::array<Record, 1024> records;
    std::size_t count = 0;
    for (const auto& element : range) {
      records[count++] = encode(element);
      if (count == records.size()) {
        stream.write(reinterpret_cast<const char*>(records.data()),
                     sizeof(Record) * count);
        count = 0;
      }
    }
    if (count)
      stream.write(reinterpret_cast<const char*>(records.data()),
                   sizeof(Record) * count);
  }

  void WriteTraverseState(const rtrt::trace::TraversePacket& packet) {
    const auto& state = packet.state;
    auto candidates = state.cand_data;
    auto stacks = state.cand_stacks;
    auto pages = state.page_table;
    if (!state.plan || state.plan->page_swaps.size() != pages.size()
        || state.plan->active.size() != stacks.size())
      throw std::logic_error("Invalid plan in traversal state log");
    auto active = state.plan->active;
    const auto timestamp =
        std::chrono::duration_cast<std::chrono::microseconds>(packet.timestamp
                                                              - start_)
            .count();
    const std::array<std::uint64_t, 5> header{
      static_cast<std::uint64_t>(timestamp),
      static_cast<std::uint64_t>(state.page_capacity),
      pages.size(),
      candidates.size(),
      stacks.size()
    };
    // Fixed-width little-endian fields. Pass readers can skip the payload using
    // the three counts without loading candidate or stack data.
    traverse_.write(reinterpret_cast<const char*>(header.data()),
                    sizeof(header));
    using Range = std::array<std::int32_t, 2>;
    WriteRecords<Range>(
        traverse_,
        pages.get_host_access(sycl::read_only),
        [](const auto& page) { return Range{ page.node_st, page.node_ed }; });
    WriteRecords<Range>(
        traverse_, state.plan->page_swaps, [](const auto& swap) {
          return swap ? Range{ swap->node_st, swap->node_ed } : Range{ -1, -1 };
        });
    WriteRecords<std::uint8_t>(traverse_,
                               active.get_host_access(sycl::read_only),
                               [](bool selected) { return selected ? 1 : 0; });
    WriteRecords<std::array<std::uint32_t, 2>>(
        traverse_,
        candidates.get_host_access(sycl::read_only),
        [](const auto& candidate) {
          return std::array{ static_cast<std::uint32_t>(candidate.node_idx),
                             Bits(candidate.t_near) };
        });
    WriteRecords<std::array<std::uint32_t, 3>>(
        traverse_,
        stacks.get_host_access(sycl::read_only),
        [](const auto& stack) {
          return std::array{ stack.ray_idx, stack.bottom, stack.top };
        });
  }

  template <typename Event>
  void WritePerfetto(const Event& packet) noexcept {
    if (!perfetto_.is_open() || perfetto_failed_) return;
    try {
      WriteEvent(packet);
      perfetto_failed_ = !perfetto_;
    } catch (...) { perfetto_failed_ = true; }
  }

  void WriteEvent(const rtrt::trace::Packet& packet) {
    std::string_view name = "log";
    std::string_view message = packet.message;
    if (message.starts_with('[')) {
      if (const auto end = message.find("]: "); end != std::string_view::npos) {
        name = message.substr(1, end - 1);
        message.remove_prefix(end + 3);
      }
    }
    WriteEventHeader(packet.timestamp, 'I', name);
    perfetto_ << ",\"s\":\"t\",\"args\":{\"message\":";
    WriteQuoted(perfetto_, message);
    perfetto_ << "}}";
  }

  void WriteEvent(const rtrt::trace::BeginEventPacket& packet) {
    WriteEventHeader(packet.timestamp, 'B', packet.event);
    perfetto_ << '}';
  }

  void WriteEvent(const rtrt::trace::EndEventPacket& packet) {
    WriteEventHeader(packet.timestamp, 'E', packet.event);
    perfetto_ << '}';
  }

  void WriteEvent(const rtrt::trace::PerfCntPacket& packet) {
    const auto& stats = packet.perf_cnt;
    WriteEventHeader(packet.timestamp, 'C', "BVH lookups per pass");
    perfetto_ << ",\"args\":{\"bvh_hits\":" << stats.hits
              << ",\"bvh_misses\":" << stats.misses
              << ",\"bvh_hit_rate\":" << stats.HitRate() << "}}";
    WriteEventHeader(packet.timestamp, 'C', "Traversal progress per pass");
    perfetto_ << ",\"args\":{\"candidate_stacks\":" << stats.candidate_stacks
              << ",\"active_stacks\":" << stats.active_stacks
              << ",\"active_percent\":" << stats.ActivePercent()
              << ",\"completed_rays\":" << stats.completed_rays
              << ",\"total_rays\":" << stats.total_rays
              << ",\"complete_percent\":" << stats.CompletePercent() << "}}";
  }

  void WriteEventHeader(std::chrono::steady_clock::time_point time,
                        char phase,
                        std::string_view name) {
    const auto timestamp =
        std::chrono::duration_cast<std::chrono::microseconds>(time - start_)
            .count();
    if (has_events_) perfetto_ << ',';
    has_events_ = true;
    perfetto_ << "\n{\"pid\":1,\"tid\":1,\"cat\":\"raytrace_runtime\",\"ts\":"
              << timestamp << ",\"ph\":\"" << phase << "\",\"name\":";
    WriteQuoted(perfetto_, name);
  }

  static void WriteQuoted(std::ostream& stream, std::string_view value) {
    constexpr std::string_view hex = "0123456789abcdef";
    stream.put('"');
    for (const unsigned char byte : value) {
      if (byte == '"' || byte == '\\')
        stream.put('\\').put(static_cast<char>(byte));
      else if (byte < 0x20)
        stream << "\\u00" << hex[byte >> 4] << hex[byte & 0xf];
      else stream.put(static_cast<char>(byte));
    }
    stream.put('"');
  }

  std::ofstream perfetto_;
  std::chrono::steady_clock::time_point start_ =
      std::chrono::steady_clock::now();
  bool has_events_ = false;
  bool perfetto_failed_ = false;
  std::ofstream counters_;
  std::size_t pass_ = 0;
  bool csv_failed_ = false;
  std::ofstream traverse_;
  std::filesystem::path trace_index_, scene_dir_;
  bool traverse_failed_ = false;
  bool clog_failed_ = false;
};
