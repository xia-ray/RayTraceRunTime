#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <format>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string_view>
#include <tuple>

#include <sycl/sycl.hpp>

#include "../logger.h"
#include "../make_scene.h"
#include "scene_camera.h"
#include <raytrace_runtime/bvh/construction/algorithm/some_alg.h>
#include <raytrace_runtime/bvh/traverse/device/policy/some_policy.h>
#include <raytrace_runtime/bvh/traverse/scheduler/some_scheduler.h>
#include <raytrace_runtime/raytrace_runtime.h>
#include <raytrace_runtime/trace/some_logger.h>

namespace {

struct LoggerConfig {
  bool perfetto_trace = false;
  bool perf_counters = false;
  bool traverse = false;
  bool clog = false;
};

template <auto PartitionAlg = rtrt::BinnedSAH<12>,
          rtrt::bvh::SomePool PoolT = rtrt::LinearPool<>,
          rtrt::Config Config = {},
          rtrt::bvh::traverse::SomeScheduler<PoolT> SchedulerT =
              rtrt::GreedyScheduler,
          rtrt::bvh::traverse::device::SomePolicy PolicyT = rtrt::FIFOPolicy,
          rtrt::Continuation Continuation = rtrt::Continuation::Stack,
          LoggerConfig Logging = {},
          rtrt::trace::SomeLogger LoggerT = ::Logger<Logging.perfetto_trace,
                                                     Logging.perf_counters,
                                                     Logging.traverse,
                                                     Logging.clog>>
requires rtrt::bvh::SomePartitionAlg<decltype(PartitionAlg)>
struct Case {
  using Pool = PoolT;
  using Scheduler = SchedulerT;
  using Policy = PolicyT;
  using Logger = LoggerT;

  std::string_view name;

  static constexpr auto kPartitionAlg = PartitionAlg;
  static constexpr auto kConfig = Config;
  static constexpr auto kContinuation = Continuation;
};

constexpr std::size_t kMemCap = 1 * 1024 * 1024;
constexpr std::size_t kPageSize = 64 * 1024;
constexpr rtrt::Config kConfig{ .page_size = kPageSize,
                                .max_page_count = kMemCap / kPageSize };
constexpr LoggerConfig kLoggerConfig{
  .perfetto_trace = true,
  .perf_counters = true,
  .traverse = true,
  .clog = false,
};
constexpr std::tuple kCases{
  Case<rtrt::BinnedSAH<12>,
       rtrt::LinearPool<>,
       kConfig,
       rtrt::GreedyScheduler,
       rtrt::FIFOPolicy,
       rtrt::Continuation::Stack,
       kLoggerConfig>{ "linear-greedy-stack" },
  Case<rtrt::BinnedSAH<12>,
       rtrt::TreeletPool<>,
       kConfig,
       rtrt::TreeletScheduler,
       rtrt::FIFOPolicy,
       rtrt::Continuation::Stack,
       kLoggerConfig>{ "treelet-stack" },
  Case<rtrt::BinnedSAH<12>,
       rtrt::BottomUpTreeletPool<>,
       kConfig,
       rtrt::TreeletScheduler,
       rtrt::FIFOPolicy,
       rtrt::Continuation::Stack,
       kLoggerConfig>{ "bottomup_treelet-stack" },
};

template <typename Spec>
void RunCase(const Spec& spec,
             const rtrt::Scene& source,
             std::span<const rtrt::Ray> rays,
             sycl::queue& queue,
             const std::filesystem::path& output_dir,
             const std::filesystem::path& scene_path) {
  auto scene = [&] {
    auto indices = source.indices;
    const auto input = indices.get_host_access(sycl::read_only);
    return rtrt::Scene{ source.vertices,
                        sycl::buffer<sycl::int3>(input.begin(), input.end()) };
  }();
  typename Spec::Logger logger(output_dir / spec.name,
                               scene_path.parent_path());
  const rtrt::BVH tree(
      scene, Spec::kPartitionAlg, typename Spec::Pool{}, logger);
  std::cout << std::format(
      "BVH size: {} MB\n",
      tree.NodeCnt() * sizeof(rtrt::Node) / (1024.0 * 1024.0));
  if constexpr (requires {
                  logger.LogTraversalInputs(tree, rays, scene_path.filename());
                })
    logger.LogTraversalInputs(tree, rays, scene_path.filename());
  const auto hits =
      rtrt::Traverse<Spec::kConfig, Spec::kContinuation, typename Spec::Policy>(
          rays, scene, tree, queue, typename Spec::Scheduler{}, logger);
  if constexpr (requires { logger.LogIntersections(hits); })
    logger.LogIntersections(hits);
  logger.Finish();
  const auto hit_count = std::ranges::count_if(
      hits, [](const auto& hit) { return std::isfinite(hit.distance); });
  std::cout << spec.name << ": " << hit_count << " / " << rays.size()
            << " rays hit\n";
}

} // namespace

int main(int argc, char** argv) try {
  if (argc < 2 || argc > 3) {
    std::cerr << "Usage: benchmark <scene.gltf|scene.glb> [output-directory]\n";
    return EXIT_FAILURE;
  }
  const auto scene_path = std::filesystem::absolute(argv[1]);
  const std::filesystem::path output_dir =
      argc == 3 ? argv[2] : "benchmark-results";
  const auto scene = rtrt::cases::MakeScene(rtrt::cases::LoadScene(scene_path));
  if (scene.indices.size() == 0)
    throw std::runtime_error("Scene has no triangles");
  const auto rays =
      rtrt::cases::MakeCamera(scene_path, scene).GenerateRays(1024, 1024);
  std::filesystem::create_directories(output_dir);
  sycl::queue queue;
  std::apply(
      [&](const auto&... spec) {
        (RunCase(spec, scene, rays, queue, output_dir, scene_path), ...);
      },
      kCases);
  return EXIT_SUCCESS;
} catch (const std::exception& error) {
  std::cerr << "benchmark: " << error.what() << '\n';
  return EXIT_FAILURE;
}
