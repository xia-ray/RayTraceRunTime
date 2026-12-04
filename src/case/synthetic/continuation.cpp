// Usage: continuation <scene.gltf|scene.glb>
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

#include <sycl/sycl.hpp>

#include "../make_scene.h"
#include "raytrace_runtime/bvh/construction/algorithm/binned_sah.h"
#include "raytrace_runtime/bvh/pool/tree.h"
#include "raytrace_runtime/bvh/traverse/scheduler/greedy.h"
#include "raytrace_runtime/bvh/traverse/traverse.h"
#include "scene_camera.h"

namespace {

using namespace rtrt;
using namespace rtrt::bvh::traverse;
using Clock = std::chrono::steady_clock;

constexpr Config kConfig{ .page_size = 1024 * 1024, .max_page_count = 4 };
constexpr std::size_t kImageSize = 1024;

struct Result {
  std::string_view mode;
  double trace_ms;
  std::size_t hits;
};

template <Continuation Mode, bvh::SomePool Pool>
Result Run(std::string_view name,
           const Scene& scene,
           const bvh::BVH<Pool>& tree,
           std::span<const Ray> rays,
           sycl::queue& queue) {
  const auto start = Clock::now();
  const auto hits = Traverse<kConfig, Mode, device::FIFO, GreedyScheduler>(
      rays, scene, tree, queue);
  const std::chrono::duration<double, std::milli> elapsed =
      Clock::now() - start;
  const auto count = std::ranges::count_if(
      hits, [](const auto& hit) { return std::isfinite(hit.distance); });
  std::cout << std::format("{} finished.\n", name) << std::flush;
  return { name, elapsed.count(), static_cast<std::size_t>(count) };
}

} // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "Usage: continuation <scene.gltf|scene.glb>\n";
    return 1;
  }
  try {
    const auto path = std::filesystem::absolute(argv[1]);
    auto scene = cases::MakeScene(cases::LoadScene(path));
    if (scene.indices.size() == 0)
      throw std::runtime_error("Scene has no triangles");
    const auto rays =
        cases::MakeCamera(path, scene).GenerateRays(kImageSize, kImageSize);
    const bvh::BVH tree(scene, bvh::BinnedSAH<12>, bvh::DFSPool<>{});
    sycl::queue queue;
    const std::array results{
      Run<Continuation::Stack>("Stack", scene, tree, rays, queue),
      Run<Continuation::Frontier>("Frontier", scene, tree, rays, queue),
      Run<Continuation::SplitStack>("SplitStack", scene, tree, rays, queue),
    };

    std::cout << std::format("\nSummary: {} | {} triangles | {} rays | DFSPool "
                             "| up to {} x {} MiB pages\n",
                             path.filename().string(),
                             scene.indices.size(),
                             rays.size(),
                             kConfig.max_page_count,
                             kConfig.page_size / (1024 * 1024));
    std::cout << std::format(
        "{:<14} {:>12} {:>10}\n", "Continuation", "Trace (ms)", "Hits");
    for (const auto& result : results)
      std::cout << std::format("{:<14} {:>12.3f} {:>10}\n",
                               result.mode,
                               result.trace_ms,
                               result.hits);
  } catch (const std::exception& error) {
    std::cerr << "continuation: " << error.what() << '\n';
    return 1;
  }
}
