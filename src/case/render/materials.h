#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include <stb_image.h>

#include "case/load_gltf.h"
#include "raytrace_runtime/ray.h"
#include "raytrace_runtime/scene.h"

namespace rtrt::cases {

class DiffuseColors {
 public:
  DiffuseColors(const Geometry& geometry, Scene& scene) : geometry_(geometry) {
    // Hit triangle IDs refer to the reordered indices produced by BVH build.
    const auto indices = scene.indices.get_host_access(sycl::read_only);
    triangles_.assign(indices.begin(), indices.end());
    images_.resize(geometry.images.size());
    for (std::size_t i = 0; i < images_.size(); ++i) {
      const auto& bytes = geometry.images[i];
      if (bytes.empty()) continue;
      if (bytes.size()
          > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::runtime_error("Base-color image is too large");
      auto& image = images_[i];
      image.pixels.reset(
          stbi_load_from_memory(reinterpret_cast<const stbi_uc*>(bytes.data()),
                                static_cast<int>(bytes.size()),
                                &image.width,
                                &image.height,
                                nullptr,
                                3));
      if (!image.pixels)
        throw std::runtime_error("Cannot decode glTF base-color image "
                                 + std::to_string(i));
    }
  }

  sycl::float3 At(const RayIntersection& hit) const {
    const auto& triangle = triangles_[hit.tri_idx];
    const auto& material =
        geometry_.materials[geometry_.vertex_materials[triangle.x()]];
    const auto& factor = material.factor;
    const sycl::float3 color(factor[0], factor[1], factor[2]);
    if (!material.image) return color;

    const auto a = Vertex(triangle.x());
    const auto ab = Vertex(triangle.y()) - a;
    const auto ac = Vertex(triangle.z()) - a;
    const auto offset =
        sycl::double3(hit.hit_pos.x(), hit.hit_pos.y(), hit.hit_pos.z()) - a;
    const auto normal = sycl::cross(ab, ac);
    const auto area_squared = sycl::dot(normal, normal);
    const auto v = sycl::dot(sycl::cross(offset, ac), normal) / area_squared;
    const auto w = sycl::dot(sycl::cross(ab, offset), normal) / area_squared;
    const auto& uv_a = geometry_.texcoords[triangle.x()];
    const auto& uv_b = geometry_.texcoords[triangle.y()];
    const auto& uv_c = geometry_.texcoords[triangle.z()];
    const auto& image = images_[*material.image];
    const int x = Texel(uv_a[0] * (1 - v - w) + uv_b[0] * v + uv_c[0] * w,
                        material.wrap_s,
                        image.width);
    const int y = Texel(uv_a[1] * (1 - v - w) + uv_b[1] * v + uv_c[1] * w,
                        material.wrap_t,
                        image.height);
    const auto* rgb = image.pixels.get()
                    + 3 * (static_cast<std::size_t>(y) * image.width + x);
    return color * sycl::float3(Linear(rgb[0]), Linear(rgb[1]), Linear(rgb[2]));
  }

 private:
  struct Image {
    int width = 0, height = 0;
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels{
      nullptr, stbi_image_free
    };
  };

  sycl::double3 Vertex(int index) const {
    const auto* p =
        geometry_.vertices.data() + 3 * static_cast<std::size_t>(index);
    return { p[0], p[1], p[2] };
  }

  static int Texel(double coordinate, fastgltf::Wrap wrap, int extent) {
    if (!std::isfinite(coordinate)) return 0;
    switch (wrap) {
      case fastgltf::Wrap::ClampToEdge:
        coordinate = std::clamp(coordinate, 0.0, 1.0);
        break;
      case fastgltf::Wrap::MirroredRepeat: {
        const auto period = coordinate - 2.0 * std::floor(coordinate / 2.0);
        coordinate = std::min(period, 2.0 - period);
        break;
      }
      case fastgltf::Wrap::Repeat:
        coordinate -= std::floor(coordinate);
        break;
    }
    return std::min(static_cast<int>(coordinate * extent), extent - 1);
  }

  static float Linear(stbi_uc channel) {
    const float srgb = channel / 255.0f;
    return srgb <= 0.04045f ? srgb / 12.92f :
                              std::pow((srgb + 0.055f) / 1.055f, 2.4f);
  }

  const Geometry& geometry_;
  std::vector<sycl::int3> triangles_;
  std::vector<Image> images_;
};

}  // namespace rtrt::cases
