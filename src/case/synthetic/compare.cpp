// Usage: compare <scene.gltf|scene.glb> [--csv]
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <format>
#include <iostream>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include "../make_scene.h"
#include "raytrace_runtime/bvh/construction/algorithm/binned_sah.h"
#include "raytrace_runtime/bvh/node.h"
#include "raytrace_runtime/bvh/pool/bottom_up_treelet.h"
#include "raytrace_runtime/bvh/pool/tree.h"
#include "raytrace_runtime/bvh/pool/treelet.h"
#include "raytrace_runtime/bvh/traverse/scheduler/greedy.h"
#include "raytrace_runtime/bvh/traverse/scheduler/treelet.h"
#include "raytrace_runtime/bvh/traverse/traverse.h"
#include "scene_camera.h"

namespace {

using namespace rtrt;
using namespace rtrt::bvh::traverse;
using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;

constexpr std::uint32_t operator""_GB(unsigned long long val) {
  return val * 1024 * 1024 * 1024;
}
constexpr std::uint32_t operator""_MB(unsigned long long val) {
  return val * 1024 * 1024;
}
constexpr std::uint32_t operator""_KB(unsigned long long val) {
  return val * 1024;
}
constexpr std::size_t kMemCap = 5_MB;
constexpr Config MakeConfig(std::uint32_t page_size) {
  return Config{
    .page_size = static_cast<int32_t>(page_size),
    .max_page_count = static_cast<int32_t>(kMemCap / page_size),
  };
}
constexpr auto kConfigs =
    std::views::iota(0, 10) | std::views::transform([](int log_size) {
      return MakeConfig((1 << log_size) * 1_KB);
    });
constexpr bvh::NodeIdx PageCapacity(Config config) {
  return config.page_size / sizeof(bvh::Node);
}
constexpr std::size_t kImageSize = 1024;

struct Measurement {
  Config config;
  std::string_view setup;
  double build_ms;
  double trace_ms;
  LookupCounters lookups;
  std::size_t hits = 0;
};

struct Result {
  Measurement measurement;
  std::vector<float> distances;
};

template <Config kConfig,
          Continuation Mode,
          device::SomePolicy Policy,
          bvh::SomePool Pool,
          SomeScheduler<Pool> Scheduler>
Result Run(std::string_view setup,
           Pool pool,
           Scheduler scheduler,
           const Scene& source,
           std::span<const Ray> rays,
           sycl::queue& queue,
           std::ostream& progress) {
  // Each build starts with the same triangle order; the vertex buffer is
  // shared.
  auto scene = [&] {
    auto source_indices = source.indices;
    const auto indices = source_indices.get_host_access(sycl::read_only);
    return Scene{ source.vertices,
                  sycl::buffer<sycl::int3>(indices.begin(), indices.end()) };
  }();
  const auto build_start = Clock::now();
  const bvh::BVH tree(scene, bvh::BinnedSAH<12>, std::move(pool));
  const auto build_end = Clock::now();

  const auto node_count = tree.NodeCnt();
  const auto bvh_bytes =
      static_cast<std::size_t>(node_count) * sizeof(bvh::Node);
  progress << std::format(
      "{}: packed BVH has {} nodes ({} bytes, {:.3f} MiB).\n",
      setup,
      node_count,
      bvh_bytes,
      static_cast<double>(bvh_bytes) / 1_MB)
           << std::flush;

  const auto trace_start = Clock::now();
  const auto [hits, lookups] = Traverse<kConfig, Mode, Policy, true>(
      rays, scene, tree, queue, scheduler);
  const auto trace_end = Clock::now();

  Result result{
    { kConfig,
     setup, Milliseconds(build_end - build_start).count(),
     Milliseconds(trace_end - trace_start).count(),
     lookups },
    {}
  };
  result.distances.reserve(hits.size());
  for (const auto& hit : hits) {
    result.measurement.hits += std::isfinite(hit.distance);
    result.distances.push_back(hit.distance);
  }
  progress << std::format("{} finished.\n", setup) << std::flush;
  return result;
}

bool SameDistance(float a, float b) {
  if (a == b) return true;
  return std::isfinite(a) && std::isfinite(b)
      && std::abs(a - b)
             <= 1e-5f * std::max({ 1.0f, std::abs(a), std::abs(b) });
}

template <Continuation Mode,
          device::SomePolicy Policy = device::FIFO,
          typename MakePool,
          typename Scheduler>
constexpr auto MakeCase(std::string_view name,
                        MakePool make_pool,
                        Scheduler scheduler) {
  return [name, make_pool, scheduler]<Config config>(const Scene& scene,
                                                     std::span<const Ray> rays,
                                                     sycl::queue& queue,
                                                     std::ostream& progress) {
    return Run<config, Mode, Policy>(
        name, make_pool(config), scheduler, scene, rays, queue, progress);
  };
}

// Add each setup here once. The sweep and output sizes follow this list.
constexpr auto kCases = std::tuple{
  MakeCase<Continuation::Stack>(
      "DFS + Greedy + Stack",
      [](Config) { return bvh::DFSPool<>{}; },
      GreedyScheduler{}),
  // MakeCase<Continuation::SplitStack>(
  //     "DFS + Greedy + SplitStack",
  //     [](Config) { return bvh::DFSPool<>{}; },
  //     GreedyScheduler{}),
  // MakeCase<Continuation::Frontier>(
  //     "DFS + Greedy + Frontier",
  //     [](Config) { return bvh::DFSPool<>{}; },
  //     GreedyScheduler{}),
  MakeCase<Continuation::Stack>(
      "Treelet + TreeletScheduler + Stack",
      [](Config config) { return bvh::TreeletPool<>{ PageCapacity(config) }; },
      TreeletScheduler{}),
  // MakeCase<Continuation::SplitStack>(
  //     "Treelet + TreeletScheduler + SplitStack",
  //     [](Config config) { return bvh::TreeletPool<>{ PageCapacity(config) };
  //     }, TreeletScheduler{}),
  // MakeCase<Continuation::Frontier>(
  //     "Treelet + TreeletScheduler + Frontier",
  //     [](Config config) { return bvh::TreeletPool<>{ PageCapacity(config) };
  //     }, TreeletScheduler{}),
  MakeCase<Continuation::Stack>(
      "BottomUpTreelet + TreeletScheduler + Stack",
      [](Config config) {
        return bvh::BottomUpTreeletPool<>{ PageCapacity(config) };
      },
      TreeletScheduler{}),
};
constexpr auto kCaseCount = std::tuple_size_v<decltype(kCases)>;

template <Config kConfig>
void CompareConfig(const Scene& scene,
                   std::span<const Ray> rays,
                   sycl::queue& queue,
                   std::ostream& progress,
                   std::span<Measurement, kCaseCount> results) {
  progress << std::format("\nRunning {} slots x {} kB\n",
                          kConfig.max_page_count,
                          kConfig.page_size / 1_KB)
           << std::flush;
  std::vector<float> reference;
  std::size_t index = 0;
  const auto run_case = [&](const auto& run) {
    auto result =
        run.template operator()<kConfig>(scene, rays, queue, progress);
    if (index == 0) {
      reference = std::move(result.distances);
    } else if (!std::ranges::equal(reference, result.distances, SameDistance)) {
      throw std::runtime_error(std::format(
          "{} and {} disagree on per-ray hit distances with {} MiB pages",
          results.front().setup,
          result.measurement.setup,
          kConfig.page_size / 1_MB));
    }
    results[index++] = result.measurement;
  };
  std::apply([&](const auto&... run) { (run_case(run), ...); }, kCases);
}

template <std::size_t... I>
auto CompareConfigs(std::index_sequence<I...>,
                    const Scene& scene,
                    std::span<const Ray> rays,
                    sycl::queue& queue,
                    std::ostream& progress) {
  std::array<Measurement, kCaseCount * sizeof...(I)> results;
  (CompareConfig<kConfigs[I]>(
       scene,
       rays,
       queue,
       progress,
       std::span{ results }.template subspan<I * kCaseCount, kCaseCount>()),
   ...);
  return results;
}

void PrintSummary(std::string_view scene_name,
                  std::size_t ray_count,
                  std::span<const Measurement> results) {
  std::cout << std::format("\nSummary: {} | {} rays | {} MiB BVH budget\n",
                           scene_name,
                           ray_count,
                           kMemCap / 1_MB);
  std::cout << std::format("{:>10} {:>6}  {:<36} {:>16} {:>12} {:>12} {:>10}\n",
                           "Page (MiB)",
                           "Slots",
                           "Setup",
                           "Build+pack (ms)",
                           "Trace (ms)",
                           "Total (ms)",
                           "Hits");
  for (const auto& run : results)
    std::cout << std::format(
        "{:>10} {:>6}  {:<36} {:>16.3f} {:>12.3f} {:>12.3f} {:>10}\n",
        run.config.page_size / 1_MB,
        run.config.max_page_count,
        run.setup,
        run.build_ms,
        run.trace_ms,
        run.build_ms + run.trace_ms,
        run.hits);
  std::cout << "Per-ray hit distances agree for all configurations.\n";
}

void WriteCsvField(std::string_view field) {
  std::cout << '"';
  for (const char ch : field) {
    if (ch == '"') std::cout << '"';
    std::cout << ch;
  }
  std::cout << '"';
}

void PrintCsv(std::string_view scene_name,
              std::size_t ray_count,
              std::span<const Measurement> results) {
  std::cout << "scene,rays,page_size_bytes,max_page_count,setup,build_pack_ms,"
               "trace_ms,total_ms,hits,bvh_hits,bvh_misses\n";
  for (const auto& run : results) {
    WriteCsvField(scene_name);
    std::cout << std::format(",{},{},{},",
                             ray_count,
                             run.config.page_size,
                             run.config.max_page_count);
    WriteCsvField(run.setup);
    std::cout << std::format(",{:.3f},{:.3f},{:.3f},{},{},{}\n",
                             run.build_ms,
                             run.trace_ms,
                             run.build_ms + run.trace_ms,
                             run.hits,
                             run.lookups.hits,
                             run.lookups.misses);
  }
}

} // namespace

int main(int argc, char** argv) {
  const bool csv = argc == 3 && std::string_view(argv[2]) == "--csv";
  if ((argc != 2 && !csv) || std::string_view(argv[1]).starts_with("--")) {
    std::cerr << "Usage: compare <scene.gltf|scene.glb> [--csv]\n";
    return 1;
  }
  try {
    const auto path = std::filesystem::absolute(argv[1]);
    const auto scene = cases::MakeScene(cases::LoadScene(path));
    if (scene.indices.size() == 0)
      throw std::runtime_error("Scene has no triangles");
    const auto rays =
        cases::MakeCamera(path, scene).GenerateRays(kImageSize, kImageSize);
    sycl::queue queue;
    const auto results =
        CompareConfigs(std::make_index_sequence<kConfigs.size()>{},
                       scene,
                       rays,
                       queue,
                       csv ? std::cerr : std::cout);
    if (csv) PrintCsv(path.filename().string(), rays.size(), results);
    else PrintSummary(path.filename().string(), rays.size(), results);
  } catch (const std::exception& error) {
    std::cerr << "compare: " << error.what() << '\n';
    return 1;
  }
}
