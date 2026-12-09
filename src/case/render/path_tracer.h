#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <random>
#include <stdexcept>
#include <vector>

#include "case/camera.h"
#include "case/render/materials.h"
#include "raytrace_runtime/raytrace_runtime.h"

namespace rtrt::cases {

inline sycl::float3 Sky(sycl::float3 direction) {
  const float t = std::clamp(0.5f * (direction.y() + 1.0f), 0.0f, 1.0f);
  return sycl::float3(0.85f, 0.85f, 0.85f) * (1.0f - t)
       + sycl::float3(0.35f, 0.60f, 1.0f) * t;
}

inline sycl::float3 SampleDiffuse(sycl::float3 normal, float u, float v) {
  const auto axis = std::abs(normal.z()) < 0.9f ? sycl::float3(0, 0, 1) :
                                                  sycl::float3(0, 1, 0);
  const auto tangent = sycl::normalize(sycl::cross(axis, normal));
  const auto bitangent = sycl::cross(normal, tangent);
  const float radius = std::sqrt(u);
  const float angle = 2 * std::numbers::pi_v<float> * v;
  return sycl::normalize(tangent * (radius * std::cos(angle))
                         + bitangent * (radius * std::sin(angle))
                         + normal * std::sqrt(1.0f - u));
}

template <bvh::SomePool Pool>
std::vector<sycl::float3> RenderDiffuse(const Scene& scene,
                                        const BVH<Pool>& tree,
                                        const DiffuseColors& albedo,
                                        const Camera& camera,
                                        sycl::queue& queue,
                                        std::size_t width,
                                        std::size_t height,
                                        std::size_t samples,
                                        float origin_offset) {
  if (samples == 0)
    throw std::invalid_argument("Sample count must be positive");
  constexpr Config config{};
  constexpr int max_bounces = 16;
  std::mt19937 random(1);
  std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
  const auto sample_pair = [&] {
    return std::array{ uniform(random), uniform(random) };
  };

  struct Path {
    std::size_t pixel;
    sycl::float3 throughput;
  };
  std::vector<sycl::float3> pixels(width * height, sycl::float3(0));
  std::vector<Path> paths;
  paths.reserve(pixels.size());
  for (std::size_t sample = 0; sample < samples; ++sample) {
    auto rays = camera.GenerateRays(width, height, sample_pair);
    paths.clear();
    for (std::size_t i = 0; i < rays.size(); ++i)
      paths.push_back({ i, sycl::float3(1) });

    for (int bounce = 0; bounce <= max_bounces && !rays.empty(); ++bounce) {
      const auto hits = Traverse<config, Continuation::Stack>(
          rays, scene, tree, queue, GreedyScheduler{});
      std::size_t next = 0;
      for (std::size_t i = 0; i < rays.size(); ++i) {
        const auto& hit = hits[i];
        auto path = paths[i];
        if (!std::isfinite(hit.distance)) {
          pixels[path.pixel] += path.throughput * Sky(rays[i].direction);
          continue;
        }
        if (bounce == max_bounces) continue;

        auto normal = hit.normal;
        if (sycl::dot(normal, rays[i].direction) > 0) normal = -normal;
        const auto [u, v] = sample_pair();
        // The cosine-weighted PDF cancels the Lambertian cosine and 1/pi.
        path.throughput *= albedo.At(hit);
        rays[next] = { hit.hit_pos + origin_offset * normal,
                       SampleDiffuse(normal, u, v) };
        paths[next++] = path;
      }
      rays.resize(next);
      paths.resize(next);
    }
  }
  for (auto& pixel : pixels) pixel /= static_cast<float>(samples);
  return pixels;
}

}  // namespace rtrt::cases
