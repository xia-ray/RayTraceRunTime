#pragma once

#include <vector>

#include <sycl/buffer.hpp>
#include <sycl/sycl.hpp>

#include "load_gltf.h"
#include "raytrace_runtime/scene.h"

namespace rtrt::cases {

inline Scene MakeScene(const Geometry& geometry) {
  std::vector<sycl::float3> vertices;
  std::vector<sycl::int3> indices;
  vertices.reserve(geometry.vertices.size() / 3);
  indices.reserve(geometry.indices.size() / 3);
  for (std::size_t i = 0; i < geometry.vertices.size(); i += 3)
    vertices.emplace_back(geometry.vertices[i],
                          geometry.vertices[i + 1],
                          geometry.vertices[i + 2]);
  for (std::size_t i = 0; i < geometry.indices.size(); i += 3)
    indices.emplace_back(
        geometry.indices[i], geometry.indices[i + 1], geometry.indices[i + 2]);
  return { sycl::buffer<sycl::float3>(vertices.begin(), vertices.end()),
           sycl::buffer<sycl::int3>(indices.begin(), indices.end()) };
}

} // namespace rtrt::cases
