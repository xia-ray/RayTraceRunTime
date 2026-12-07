// Usage: simple <scene.gltf|scene.glb> [output.ppm] [--perfetto trace.json]
// Renders static triangle geometry, with an interior camera for Sponza.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <limits>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <tuple>

#include <sycl/aliases.hpp>

#include "../camera.h"
#include "../make_scene.h"
#include "../perfetto_logger.h"
#include "raytrace_runtime/bvh/traverse/compact.h"
#include "raytrace_runtime/bvh/traverse/device/policy/fifo.h"
#include <raytrace_runtime/bvh/construction/algorithm/binned_sah.h>
#include <raytrace_runtime/bvh/pool/tree.h>
#include <raytrace_runtime/bvh/traverse/scheduler/greedy.h>
#include <raytrace_runtime/bvh/traverse/traverse.h>
#include <raytrace_runtime/trace/packet.h>


int main(int argc, char** argv) {
  using namespace rtrt;
  using namespace rtrt::cases;
  try {
    if (argc < 2)
      throw std::invalid_argument(
          "Usage: simple <scene.gltf|scene.glb> [output.ppm] "
          "[--perfetto trace.json]");
    const auto scene_path = std::filesystem::absolute(argv[1]);
    std::optional<std::filesystem::path> output_path, trace_path;
    for (int i = 2; i < argc; ++i) {
      const std::string_view arg = argv[i];
      if (arg == "--perfetto") {
        if (trace_path || i + 1 == argc
            || std::string_view(argv[i + 1]).starts_with("--"))
          throw std::invalid_argument("--perfetto expects one trace file");
        trace_path.emplace(argv[++i]);
      } else if (arg.starts_with("--") || output_path) {
        throw std::invalid_argument(std::format("Unexpected argument {}", arg));
      } else {
        output_path.emplace(argv[i]);
      }
    }
    const auto trace_start = std::chrono::steady_clock::now();
    auto geometry = LoadScene(scene_path);
    std::optional<trace::PerfettoLogger> perfetto;
    if (trace_path) perfetto.emplace(*trace_path);
    auto logger = [&](const trace::Packet& packet) noexcept {
      if (perfetto) {
        (*perfetto)(packet);
        return;
      }
      const auto elapsed = std::chrono::duration<double, std::milli>(
          packet.timestamp - trace_start);
      std::fprintf(
          stderr, "%10.3f ms %s\n", elapsed.count(), packet.message.c_str());
    };
    const sycl::context context{ sycl::device{ sycl::default_selector_v } };
    {
      auto scene = MakeScene(geometry);
      bvh::BVH tree(scene, bvh::BinnedSAH<12>, bvh::DFSPool<>{}, logger);
      constexpr size_t width = 1024, height = 1024;
      const Camera camera = [&] {
        // Positions are in world coordinates after Sponza's glTF node scale.
        if (scene_path.stem() == "Sponza")
          return Camera({ 9.0f, 1.55f, 0.0f }, { -8.0f, 2.5f, 0.0f }, 60.0f);

        const float infinity = std::numeric_limits<float>::infinity();
        sycl::float3 lower(infinity), upper(-infinity);
        for (size_t i = 0; i < geometry.vertices.size(); i += 3) {
          const sycl::float3 p(geometry.vertices[i],
                               geometry.vertices[i + 1],
                               geometry.vertices[i + 2]);
          lower = sycl::fmin(lower, p);
          upper = sycl::fmax(upper, p);
        }
        const auto center = sycl::float3(0, 1, 0);
        const auto extent = upper - lower;
        const float radius = 0.5f * sycl::length(extent);
        if (!std::isfinite(radius) || radius <= 0.0f)
          throw std::runtime_error(
              "Scene bounds must have a finite, nonzero extent");
        constexpr float vertical_fov_deg = 45.0f;
        const float tan_half_fov =
            std::tan(vertical_fov_deg * (std::numbers::pi_v<float> / 360.0f));
        const float camera_distance =
            radius * 1.1f * std::sqrt(1.0f + tan_half_fov * tan_half_fov)
            / tan_half_fov;
        const auto eye = center + sycl::float3(0.0f, 0.0f, camera_distance);
        return Camera(eye, center, vertical_fov_deg);
      }();
      const auto rays = camera.GenerateRays(width, height);
      sycl::queue queue(context, context.get_devices().front());
      constexpr bvh::traverse::Config config{ .page_size = 1024 * 1024,
                                              .max_page_count = 4 };

      auto start = std::chrono::steady_clock::now();
      auto hits = std::get<0>(
          bvh::traverse::Traverse<config,
                                  bvh::traverse::Continuation::SplitStack,
                                  bvh::traverse::device::FIFO,
                                  true>(rays,
                                        scene,
                                        tree,
                                        queue,
                                        bvh::traverse::GreedyScheduler{},
                                        logger));
      auto end = std::chrono::steady_clock::now();
      std::cout << std::format("Latency: {:%S}\n", end - start);

      if (perfetto) perfetto->Finish();
      const auto output = output_path.value_or("output.ppm");
      std::ofstream image(output, std::ios::binary);
      if (!image) throw std::runtime_error("Cannot open output image");
      image << "P6\n" << width << ' ' << height << "\n255\n";
      size_t hit_count = 0;
      for (size_t i = 0; i < rays.size(); ++i) {
        unsigned char rgb[3] = { 24, 28, 36 };
        if (std::isfinite(hits[i].distance)) {
          ++hit_count;
          // Display geometric normals as RGB; materials and textures are
          // ignored.
          for (int c = 0; c < 3; ++c)
            rgb[c] = static_cast<unsigned char>(
                255.0f
                * std::clamp(hits[i].normal[c] * 0.5f + 0.5f, 0.0f, 1.0f));
        }
        image.write(reinterpret_cast<const char*>(rgb), sizeof(rgb));
      }
      image.close();
      if (!image) throw std::runtime_error("Failed to write output image");
      std::cout << "Loaded " << geometry.vertices.size() / 3 << " vertices, "
                << geometry.indices.size() / 3 << " triangles; " << hit_count
                << " rays hit. Wrote " << output << '\n';
    }

    return 0;
  } catch (const std::exception& error) {
    std::cerr << "simple: " << error.what() << '\n';
    return 1;
  }
}
