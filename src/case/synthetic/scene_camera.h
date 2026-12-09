#pragma once

#include <filesystem>

#include "case/camera.h"
#include "raytrace_runtime/bvh/construction/aabb.h"
#include "raytrace_runtime/scene.h"

namespace rtrt::cases {

inline Camera MakeCamera(const std::filesystem::path& path,
                         const Scene& scene) {
  if (path.stem() == "Sponza")
    return Camera({ 9.0f, 1.55f, 0.0f }, { -8.0f, 2.5f, 0.0f }, 60.0f);

  auto vertices = scene.vertices;
  const auto access = vertices.get_host_access(sycl::read_only);
  const auto bounds =
      bvh::AABB::FromVertices({ access.get_pointer(), access.size() });
  const auto extent = bounds.ub - bounds.lb;
  const auto center = bounds.lb + 0.5f * extent;
  const float distance = 1.5f * sycl::length(extent);
  return Camera(center + sycl::float3(0.0f, 0.0f, distance), center, 45.0f);
}

} // namespace rtrt::cases
