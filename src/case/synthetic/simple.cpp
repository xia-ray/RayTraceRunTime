// Usage: simple <scene.gltf|scene.glb> [output.ppm]
// Renders static triangle geometry with an automatically framed camera.
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "../load_gltf.h"
#include "raytrace_runtime/bvh/construction/algorithm/binned_sah.h"
#include "raytrace_runtime/bvh/pool/linear.h"
#include "raytrace_runtime/bvh/traverse/mem_scheduler/greedy.h"
#include "raytrace_runtime/bvh/traverse/traverse.h"

int main(int argc, char** argv) {
  using namespace rtrt;
  using namespace rtrt::cases;
  if (argc < 2 || argc > 3) {
    std::cerr << "Usage: simple <scene.gltf|scene.glb> [output.ppm]\n";
    return 1;
  }
  try {
    auto geometry = LoadScene(std::filesystem::absolute(argv[1]));
    const sycl::context context{ sycl::device{ sycl::default_selector_v } };
    {
      Scene scene;
      for (size_t i = 0; i < geometry.vertices.size(); i += 3)
        scene.vertices.emplace_back(geometry.vertices[i],
                                    geometry.vertices[i + 1],
                                    geometry.vertices[i + 2]);
      for (size_t i = 0; i < geometry.indices.size(); i += 3)
        scene.indices.emplace_back(geometry.indices[i],
                                   geometry.indices[i + 1],
                                   geometry.indices[i + 2]);
      bvh::BVH tree(scene, bvh::BinnedSAH<12>, bvh::LinearPool<>{});
      const float infinity = std::numeric_limits<float>::infinity();
      sycl::float3 lower(infinity), upper(-infinity);
      for (size_t i = 0; i < geometry.vertices.size(); i += 3) {
        const sycl::float3 p(geometry.vertices[i],
                             geometry.vertices[i + 1],
                             geometry.vertices[i + 2]);
        lower = sycl::fmin(lower, p);
        upper = sycl::fmax(upper, p);
      }
      const auto center = lower * 0.5f + upper * 0.5f;
      const auto extent = upper - lower;
      const float radius = 0.5f * sycl::length(extent);
      if (!std::isfinite(radius) || radius <= 0.0f)
        throw std::runtime_error(
            "Scene bounds must have a finite, nonzero extent");
      constexpr size_t width = 512, height = 512;
      constexpr float tan_half_fov =
          0.41421356f;  // 45 degree vertical field of view.
      const float camera_distance =
          radius * 1.1f * std::sqrt(1.0f + tan_half_fov * tan_half_fov)
          / tan_half_fov;
      const auto eye = center + sycl::float3(0.0f, 0.0f, camera_distance);
      std::vector<rtrt::Ray> rays(width * height);
      for (size_t y = 0; y < height; ++y) {
        for (size_t x = 0; x < width; ++x) {
          const float u = (2.0f * (x + 0.5f) / width - 1.0f) * tan_half_fov;
          const float v = (1.0f - 2.0f * (y + 0.5f) / height) * tan_half_fov;
          rays[y * width + x] = { eye,
                                  sycl::normalize(sycl::float3(u, v, -1.0f)) };
        }
      }
      sycl::queue queue(context, context.get_devices().front());
      constexpr bvh::traverse::Config config{ 64 * 1024 };
      bvh::traverse::GreedyScheduler<config> scheduler(tree);
      auto hits =
          bvh::traverse::Traverse<config>(rays, scene, tree, queue, scheduler);
      const std::filesystem::path output = argc == 3 ? argv[2] : "output.ppm";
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
