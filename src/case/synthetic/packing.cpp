// Usage: packing <scene.gltf|scene.glb>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <format>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>

#include <sycl/sycl.hpp>

#include "../make_scene.h"
#include "raytrace_runtime/bvh/construction/algorithm/binned_sah.h"
#include "raytrace_runtime/bvh/pool/linear.h"
#include "raytrace_runtime/bvh/pool/tree.h"
#include "raytrace_runtime/bvh/traverse/compact.h"
#include "raytrace_runtime/bvh/traverse/device/policy/fifo.h"
#include "raytrace_runtime/bvh/traverse/scheduler/greedy.h"
#include "raytrace_runtime/bvh/traverse/traverse.h"
#include "scene_camera.h"

namespace {

using namespace rtrt;
using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;

constexpr bvh::traverse::Config kConfig{ .page_size = 1024 * 1024,
                                         .max_page_count = 4 };
constexpr std::size_t kImageSize = 1024;

struct Result {
  std::string_view pool;
  double build_ms;
  double trace_ms;
  std::size_t hits;
};

template <bvh::SomePool Pool>
Result Run(std::string_view name,
           Pool pool,
           const Scene& source,
           std::span<const Ray> rays,
           sycl::queue& queue) {
  // Construction partitions the scene's triangle indices in place.
  auto scene = [&] {
    auto original = source.indices;
    const auto indices = original.get_host_access(sycl::read_only);
    return Scene{ source.vertices,
                  sycl::buffer<sycl::int3>(indices.begin(), indices.end()) };
  }();
  const auto build_start = Clock::now();
  bvh::BVH tree(scene, bvh::BinnedSAH<12>, std::move(pool));
  const auto build_end = Clock::now();

  const auto trace_start = Clock::now();
  const auto hits = bvh::traverse::Traverse<kConfig,
                                            bvh::traverse::Continuation::Stack,
                                            bvh::traverse::device::FIFO,
                                            bvh::traverse::GreedyScheduler>(
      rays, scene, tree, queue);
  const auto trace_end = Clock::now();
  const auto hit_count = std::ranges::count_if(
      hits, [](const auto& hit) { return std::isfinite(hit.distance); });

  std::cout << std::format("{} finished.\n", name) << std::flush;
  return { name,
           Milliseconds(build_end - build_start).count(),
           Milliseconds(trace_end - trace_start).count(),
           static_cast<std::size_t>(hit_count) };
}

} // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "Usage: packing <scene.gltf|scene.glb>\n";
    return 1;
  }

  try {
    const auto path = std::filesystem::absolute(argv[1]);
    const auto geometry = rtrt::cases::LoadScene(path);
    const auto scene = rtrt::cases::MakeScene(geometry);
    if (scene.indices.size() == 0)
      throw std::runtime_error("Scene has no triangles");

    const auto rays = rtrt::cases::MakeCamera(path, scene)
                          .GenerateRays(kImageSize, kImageSize);
    sycl::queue queue;
    const std::array results{
      Run("LinearPool", bvh::LinearPool<>{}, scene, rays, queue),
      Run("DFSPool", bvh::DFSPool<>{}, scene, rays, queue),
      Run("BFSPool", bvh::BFSPool<>{}, scene, rays, queue),
    };

    std::cout << std::format(
        "\nSummary: {} | {} triangles | {} rays | {} MiB per BVH page\n",
        path.filename().string(),
        scene.indices.size(),
        rays.size(),
        kConfig.page_size / (1024 * 1024));
    std::cout << std::format("{:<12} {:>16} {:>12} {:>12} {:>10}\n",
                             "Pool",
                             "Build+pack (ms)",
                             "Trace (ms)",
                             "Total (ms)",
                             "Hits");
    for (const auto& result : results)
      std::cout << std::format("{:<12} {:>16.3f} {:>12.3f} {:>12.3f} {:>10}\n",
                               result.pool,
                               result.build_ms,
                               result.trace_ms,
                               result.build_ms + result.trace_ms,
                               result.hits);
  } catch (const std::exception& error) {
    std::cerr << "packing: " << error.what() << '\n';
    return 1;
  }
}
