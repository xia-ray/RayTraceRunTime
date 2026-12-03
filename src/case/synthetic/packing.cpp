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

#include "../camera.h"
#include "../load_gltf.h"
#include "raytrace_runtime/bvh/construction/aabb.h"
#include "raytrace_runtime/bvh/construction/algorithm/binned_sah.h"
#include "raytrace_runtime/bvh/pool/linear.h"
#include "raytrace_runtime/bvh/pool/tree.h"
#include "raytrace_runtime/bvh/traverse/mem_scheduler/greedy.h"
#include "raytrace_runtime/bvh/traverse/traverse.h"

namespace {

using namespace rtrt;
using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;

constexpr bvh::traverse::Config kConfig{ 1024 * 1024 };
constexpr std::size_t kImageSize = 1024;

struct Result {
  std::string_view pool;
  double build_ms;
  double trace_ms;
  std::size_t hits;
};

Camera MakeCamera(const std::filesystem::path& path, const Scene& scene) {
  if (path.stem() == "Sponza")
    return Camera({ 9.0f, 1.55f, 0.0f }, { -8.0f, 2.5f, 0.0f }, 60.0f);

  const auto bounds = bvh::AABB::FromVertices(scene.vertices);
  const auto extent = bounds.ub - bounds.lb;
  const auto center = bounds.lb + 0.5f * extent;
  const float distance = 1.5f * sycl::length(extent);
  return Camera(center + sycl::float3(0.0f, 0.0f, distance), center, 45.0f);
}

template <bvh::SomePool Pool>
Result Run(std::string_view name,
           Pool pool,
           const Scene& source,
           std::span<const Ray> rays,
           sycl::queue& queue) {
  // Construction partitions the scene's triangle indices in place.
  auto scene = source;
  const auto build_start = Clock::now();
  bvh::BVH tree(scene, bvh::BinnedSAH<12>, std::move(pool));
  const auto build_end = Clock::now();

  bvh::traverse::GreedyScheduler<kConfig> scheduler(tree);
  const auto trace_start = Clock::now();
  const auto hits =
      bvh::traverse::Traverse<kConfig>(rays, scene, tree, queue, scheduler);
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
    Scene scene;
    scene.vertices.reserve(geometry.vertices.size() / 3);
    scene.indices.reserve(geometry.indices.size() / 3);
    for (std::size_t i = 0; i < geometry.vertices.size(); i += 3)
      scene.vertices.emplace_back(geometry.vertices[i],
                                  geometry.vertices[i + 1],
                                  geometry.vertices[i + 2]);
    for (std::size_t i = 0; i < geometry.indices.size(); i += 3)
      scene.indices.emplace_back(geometry.indices[i],
                                 geometry.indices[i + 1],
                                 geometry.indices[i + 2]);
    if (scene.indices.empty())
      throw std::runtime_error("Scene has no triangles");

    const auto rays =
        MakeCamera(path, scene).GenerateRays(kImageSize, kImageSize);
    sycl::queue queue;
    const std::array results{
      Run("LinearPool", bvh::LinearPool<>{}, scene, rays, queue),
      Run("DFSPool", bvh::DFSPool<>{}, scene, rays, queue),
      Run("BFSPool", bvh::BFSPool<>{}, scene, rays, queue),
    };

    std::cout << std::format(
        "\nSummary: {} | {} triangles | {} rays | {} MiB BVH budget\n",
        path.filename().string(),
        scene.indices.size(),
        rays.size(),
        kConfig.bvh_mem_capacity / (1024 * 1024));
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
