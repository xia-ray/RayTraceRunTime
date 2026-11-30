#pragma once

#include <cstdint>
#include <fastgltf/core.hpp>
#include <fastgltf/tools.hpp>
#include <filesystem>
#include <string>
#include <vector>

namespace rtrt::cases {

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

}  // namespace rtrt::cases
