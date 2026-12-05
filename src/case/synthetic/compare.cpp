// Usage: compare <scene.gltf|scene.glb>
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
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include "../make_scene.h"
#include "raytrace_runtime/bvh/construction/algorithm/binned_sah.h"
#include "raytrace_runtime/bvh/node.h"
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
constexpr std::size_t kMemCap = 1_GB;
constexpr Config MakeConfig(std::uint32_t page_size) {
  return Config{
    .page_size = static_cast<int32_t>(page_size),
    .max_page_count = static_cast<int32_t>(kMemCap / page_size),
  };
}
constexpr auto kConfigs =
    std::views::iota(0, 10) | std::views::transform([](int log_size) {
      return MakeConfig((1 << log_size) * 1_MB);
    });
constexpr bvh::NodeIdx PageCapacity(Config config) {
  return config.page_size / sizeof(bvh::Node);
}
constexpr std::size_t kImageSize = 1024;

struct Measurement {
  std::string_view setup;
  double build_ms;
  double trace_ms;
  std::size_t hits = 0;
};

struct Result {
  Measurement measurement;
  std::vector<float> distances;
};

struct ConfigResult {
  Config config;
  std::array<Measurement, 2> measurements;
};

template <Config kConfig,
          Continuation Mode,
          bvh::SomePool Pool,
          SomeScheduler<Pool> Scheduler>
Result Run(std::string_view setup,
           Pool pool,
           Scheduler scheduler,
           const Scene& source,
           std::span<const Ray> rays,
           sycl::queue& queue) {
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

  const auto trace_start = Clock::now();
  const auto hits = Traverse<kConfig, Mode, device::FIFO>(
      rays, scene, tree, queue, scheduler);
  const auto trace_end = Clock::now();

  Result result{
    { setup,
     Milliseconds(build_end - build_start).count(),
     Milliseconds(trace_end - trace_start).count() },
    {}
  };
  result.distances.reserve(hits.size());
  for (const auto& hit : hits) {
    result.measurement.hits += std::isfinite(hit.distance);
    result.distances.push_back(hit.distance);
  }
  std::cout << std::format("{} finished.\n", setup) << std::flush;
  return result;
}

bool SameDistance(float a, float b) {
  if (a == b) return true;
  return std::isfinite(a) && std::isfinite(b)
      && std::abs(a - b)
             <= 1e-5f * std::max({ 1.0f, std::abs(a), std::abs(b) });
}

template <Config kConfig>
ConfigResult CompareConfig(const Scene& scene,
                           std::span<const Ray> rays,
                           sycl::queue& queue) {
  std::cout << std::format("\nRunning {} slots x {} MiB\n",
                           kConfig.max_page_count,
                           kConfig.page_size / 1_MB)
            << std::flush;
  const std::array results{
    Run<kConfig, Continuation::Stack>("DFS + Greedy + Stack",
                                      bvh::DFSPool<>{},
                                      GreedyScheduler{},
                                      scene,
                                      rays,
                                      queue),
    Run<kConfig, Continuation::Stack>(
        "Treelet + TreeletScheduler + Stack",
        bvh::TreeletPool<>{ PageCapacity(kConfig) },
        TreeletScheduler{},
        scene,
        rays,
        queue),
  };

  if (!std::ranges::equal(
          results[0].distances, results[1].distances, SameDistance))
    throw std::runtime_error(std::format(
        "The setups disagree on per-ray hit distances with {} MiB pages",
        kConfig.page_size / 1_MB));
  return {
    kConfig, { results[0].measurement, results[1].measurement }
  };
}

template <std::size_t... I>
auto CompareConfigs(std::index_sequence<I...>,
                    const Scene& scene,
                    std::span<const Ray> rays,
                    sycl::queue& queue) {
  return std::array{ CompareConfig<kConfigs[I]>(scene, rays, queue)... };
}

void PrintSummary(std::string_view scene_name,
                  std::size_t ray_count,
                  std::span<const ConfigResult> results) {
  std::cout << std::format(
      "\nSummary: {} | {} rays | FIFO | {} MiB BVH budget\n",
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
  for (const auto& config_result : results)
    for (const auto& run : config_result.measurements)
      std::cout << std::format(
          "{:>10} {:>6}  {:<36} {:>16.3f} {:>12.3f} {:>12.3f} {:>10}\n",
          config_result.config.page_size / 1_MB,
          config_result.config.max_page_count,
          run.setup,
          run.build_ms,
          run.trace_ms,
          run.build_ms + run.trace_ms,
          run.hits);
  std::cout << "Per-ray hit distances agree for all configurations.\n";
}

} // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "Usage: compare <scene.gltf|scene.glb>\n";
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
    const auto results = CompareConfigs(
        std::make_index_sequence<kConfigs.size()>{}, scene, rays, queue);
    PrintSummary(path.filename().string(), rays.size(), results);
  } catch (const std::exception& error) {
    std::cerr << "compare: " << error.what() << '\n';
    return 1;
  }
}
