// Usage: simple <scene.gltf|scene.glb> [output.ppm]
// Renders static triangle geometry with an automatically framed camera.
#include <algorithm>
#include <cmath>
#include <fastgltf/core.hpp>
#include <fastgltf/tools.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "raytrace_runtime/scene.h"

namespace {

struct Geometry {
  std::vector<float> vertices;
  std::vector<int32_t> indices;
};

Geometry LoadScene(const std::filesystem::path& path) {
  auto data = fastgltf::GltfDataBuffer::FromPath(path);
  if (data.error() != fastgltf::Error::None)
    throw std::runtime_error(
        "Cannot read glTF: "
        + std::string(fastgltf::getErrorMessage(data.error())));
  fastgltf::Parser parser;
  auto loaded = parser.loadGltf(
      data.get(), path.parent_path(), fastgltf::Options::LoadExternalBuffers);
  if (loaded.error() != fastgltf::Error::None)
    throw std::runtime_error(
        "Cannot parse glTF: "
        + std::string(fastgltf::getErrorMessage(loaded.error())));
  auto& asset = loaded.get();
  if (const auto error = fastgltf::validate(asset);
      error != fastgltf::Error::None)
    throw std::runtime_error("Invalid glTF: "
                             + std::string(fastgltf::getErrorMessage(error)));
  if (asset.scenes.empty()) throw std::runtime_error("glTF has no scenes");

  Geometry geometry;
  size_t skipped = 0;
  fastgltf::iterateSceneNodes(
      asset,
      asset.defaultScene.value_or(0),
      fastgltf::math::fmat4x4(),
      [&](const fastgltf::Node& node,
          const fastgltf::math::fmat4x4& transform) {
        if (!node.meshIndex) return;
        if (node.skinIndex)
          throw std::runtime_error(
              "This static example does not support skinned meshes");
        for (const auto& primitive : asset.meshes[*node.meshIndex].primitives) {
          if (primitive.type != fastgltf::PrimitiveType::Triangles) {
            ++skipped;
            continue;
          }
          const auto attribute = primitive.findAttribute("POSITION");
          if (attribute == primitive.attributes.end())
            throw std::runtime_error(
                "Triangle primitive has no POSITION attribute");
          const auto& positions = asset.accessors[attribute->accessorIndex];
          if (positions.type != fastgltf::AccessorType::Vec3)
            throw std::runtime_error("POSITION must contain vec3 values");
          const size_t base = geometry.vertices.size() / 3;
          const auto max_index =
              static_cast<size_t>(std::numeric_limits<int32_t>::max());
          if (positions.count > max_index || base > max_index - positions.count)
            throw std::runtime_error(
                "Scene exceeds the supported vertex count");
          // Accessor helpers handle interleaved, normalized and sparse data.
          fastgltf::iterateAccessor<fastgltf::math::fvec3>(
              asset, positions, [&](auto position) {
                const auto world =
                    transform
                    * fastgltf::math::fvec4(
                        position[0], position[1], position[2], 1.0f);
                geometry.vertices.insert(geometry.vertices.end(),
                                         { world[0], world[1], world[2] });
              });
          auto append_index = [&](uint32_t index) {
            if (index >= positions.count)
              throw std::runtime_error("Primitive vertex index out of range");
            geometry.indices.push_back(static_cast<int32_t>(base + index));
          };
          if (primitive.indicesAccessor) {
            const auto& indices = asset.accessors[*primitive.indicesAccessor];
            if (indices.count % 3 != 0)
              throw std::runtime_error(
                  "Triangle index count must be divisible by 3");
            fastgltf::iterateAccessor<uint32_t>(asset, indices, append_index);
          } else {
            if (positions.count % 3 != 0)
              throw std::runtime_error(
                  "Triangle vertex count must be divisible by 3");
            for (uint32_t i = 0; i < positions.count; ++i) append_index(i);
          }
        }
      });
  if (skipped)
    std::cerr << "Skipped " << skipped << " non-triangle primitives\n";
  if (geometry.indices.empty())
    throw std::runtime_error("Scene contains no triangle geometry");
  return geometry;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || argc > 3) {
    std::cerr << "Usage: simple <scene.gltf|scene.glb> [output.ppm]\n";
    return 1;
  }
  try {
    auto geometry = LoadScene(std::filesystem::absolute(argv[1]));
    rtrt::Scene scene(sycl::span<float>(geometry.vertices),
                      sycl::span<int32_t>(geometry.indices));
    scene.BuildBVH();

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
    const float camera_distance = radius * 1.1f
                                * std::sqrt(1.0f + tan_half_fov * tan_half_fov)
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
    auto intersections = scene.Trace(sycl::span<rtrt::Ray>(rays));
    auto hits = intersections.get_host_access(sycl::read_only);
    const std::filesystem::path output = argc == 3 ? argv[2] : "output.ppm";
    std::ofstream image(output, std::ios::binary);
    if (!image) throw std::runtime_error("Cannot open output image");
    image << "P6\n" << width << ' ' << height << "\n255\n";
    size_t hit_count = 0;
    for (size_t i = 0; i < rays.size(); ++i) {
      unsigned char rgb[3] = { 24, 28, 36 };
      if (hits[i].distance >= 0.0f) {
        ++hit_count;
        // Display geometric normals as RGB; materials and textures are ignored.
        for (int c = 0; c < 3; ++c)
          rgb[c] = static_cast<unsigned char>(
              255.0f * std::clamp(hits[i].normal[c] * 0.5f + 0.5f, 0.0f, 1.0f));
      }
      image.write(reinterpret_cast<const char*>(rgb), sizeof(rgb));
    }
    image.close();
    if (!image) throw std::runtime_error("Failed to write output image");
    std::cout << "Loaded " << geometry.vertices.size() / 3 << " vertices, "
              << geometry.indices.size() / 3 << " triangles; " << hit_count
              << " rays hit. Wrote " << output << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "simple: " << error.what() << '\n';
    return 1;
  }
}
