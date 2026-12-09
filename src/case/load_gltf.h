#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include <fastgltf/core.hpp>
#include <fastgltf/tools.hpp>

namespace rtrt::cases {

struct DiffuseMaterial {
  std::array<float, 3> factor{ 1, 1, 1 };
  std::optional<std::size_t> image;
  fastgltf::Wrap wrap_s = fastgltf::Wrap::Repeat;
  fastgltf::Wrap wrap_t = fastgltf::Wrap::Repeat;
};

struct Geometry {
  std::vector<float> vertices;
  std::vector<int32_t> indices;
  // Each primitive has its own vertex range, even when it shares an accessor.
  std::vector<std::size_t> vertex_materials;
  std::vector<std::array<float, 2>> texcoords;
  std::vector<DiffuseMaterial> materials;
  std::vector<std::vector<std::byte>> images;
};

inline std::span<const std::byte> LoadedBytes(const fastgltf::DataSource& data) {
  return std::visit(
      [](const auto& source) -> std::span<const std::byte> {
        if constexpr (requires { source.bytes; })
          return { source.bytes.data(), source.bytes.size() };
        else throw std::runtime_error("glTF image bytes are unavailable");
      },
      data);
}

inline std::span<const std::byte> ImageBytes(const fastgltf::Asset& asset,
                                             std::size_t image) {
  const auto& data = asset.images[image].data;
  if (const auto* source = std::get_if<fastgltf::sources::BufferView>(&data)) {
    const auto& view = asset.bufferViews[source->bufferViewIndex];
    const auto bytes = LoadedBytes(asset.buffers[view.bufferIndex].data);
    if (view.byteOffset > bytes.size() ||
        view.byteLength > bytes.size() - view.byteOffset)
      throw std::runtime_error("glTF image buffer view is out of bounds");
    return bytes.subspan(view.byteOffset, view.byteLength);
  }
  return LoadedBytes(data);
}

inline Geometry LoadScene(const std::filesystem::path& path,
                          bool load_textures = false) {
  auto data = fastgltf::GltfDataBuffer::FromPath(path);
  if (data.error() != fastgltf::Error::None)
    throw std::runtime_error(
        "Cannot read glTF: "
        + std::string(fastgltf::getErrorMessage(data.error())));
  fastgltf::Parser parser(fastgltf::Extensions::KHR_texture_transform);
  auto options = fastgltf::Options::LoadExternalBuffers;
  if (load_textures) options |= fastgltf::Options::LoadExternalImages;
  auto loaded = parser.loadGltf(data.get(), path.parent_path(), options);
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
  geometry.materials.resize(asset.materials.size() + 1);
  if (load_textures) geometry.images.resize(asset.images.size());
  for (std::size_t i = 0; i < asset.materials.size(); ++i) {
    const auto& pbr = asset.materials[i].pbrData;
    auto& material = geometry.materials[i];
    for (std::size_t channel = 0; channel < material.factor.size(); ++channel)
      material.factor[channel] = static_cast<float>(pbr.baseColorFactor[channel]);
    if (!load_textures || !pbr.baseColorTexture) continue;

    const auto& texture = asset.textures[pbr.baseColorTexture->textureIndex];
    if (!texture.imageIndex)
      throw std::runtime_error("Base-color texture has no PNG or JPEG image");
    material.image = *texture.imageIndex;
    auto& image = geometry.images[*material.image];
    if (image.empty()) {
      const auto bytes = ImageBytes(asset, *material.image);
      image.assign(bytes.begin(), bytes.end());
    }
    if (texture.samplerIndex) {
      const auto& sampler = asset.samplers[*texture.samplerIndex];
      material.wrap_s = sampler.wrapS;
      material.wrap_t = sampler.wrapT;
    }
  }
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
          const auto material = primitive.materialIndex.value_or(asset.materials.size());
          if (load_textures) {
            geometry.texcoords.resize(base + positions.count);
            if (geometry.materials[material].image) {
              const auto& texture = *asset.materials[material].pbrData.baseColorTexture;
              const auto& transform = texture.transform;
              const auto set = transform ?
                                   transform->texCoordIndex.value_or(texture.texCoordIndex) :
                                   texture.texCoordIndex;
              const auto uv = primitive.findAttribute("TEXCOORD_" + std::to_string(set));
              if (uv == primitive.attributes.end())
                throw std::runtime_error("Base-color texture has no matching UVs");
              const auto& accessor = asset.accessors[uv->accessorIndex];
              if (accessor.count != positions.count || accessor.type != fastgltf::AccessorType::Vec2)
                throw std::runtime_error("Invalid base-color texture coordinates");
              auto index = base;
              fastgltf::iterateAccessor<fastgltf::math::fvec2>(
                  asset, accessor, [&](auto value) {
                    float u = value[0], v = value[1];
                    if (transform) {
                      const auto x = u * transform->uvScale[0];
                      const auto y = v * transform->uvScale[1];
                      const auto c = std::cos(transform->rotation);
                      const auto s = std::sin(transform->rotation);
                      u = transform->uvOffset[0] + c * x - s * y;
                      v = transform->uvOffset[1] + s * x + c * y;
                    }
                    geometry.texcoords[index++] = { u, v };
                  });
            }
          }
          // Accessor helpers handle interleaved, normalized and sparse data.
          fastgltf::iterateAccessor<fastgltf::math::fvec3>(
              asset, positions, [&](auto position) {
                const auto world =
                    transform
                    * fastgltf::math::fvec4(
                        position[0], position[1], position[2], 1.0f);
                geometry.vertices.insert(geometry.vertices.end(),
                                         { world[0], world[1], world[2] });
                geometry.vertex_materials.push_back(material);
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
