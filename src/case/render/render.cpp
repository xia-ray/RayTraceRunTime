#include <charconv>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string_view>

#include <sycl/sycl.hpp>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#include <stb_image.h>
#undef STB_IMAGE_IMPLEMENTATION

#include "case/make_scene.h"
#include "case/render/image.h"
#include "case/render/path_tracer.h"

namespace {

template <typename Number>
Number ParseNumber(std::string_view text) {
  Number number{};
  const auto end = text.data() + text.size();
  const auto [ptr, error] = std::from_chars(text.data(), end, number);
  if (error != std::errc{} || ptr != end || !std::isfinite(number))
    throw std::invalid_argument(
        "Expected a finite camera coordinate or sample count");
  return number;
}

} // namespace

int main(int argc, char** argv) try {
  if (argc < 5 || argc > 7) {
    std::cerr << "Usage: render <scene.gltf|scene.glb> <eye-x> <eye-y> <eye-z>"
                 " [output.ppm] [samples-per-pixel]\n";
    return EXIT_FAILURE;
  }
  const auto path = std::filesystem::absolute(argv[1]);
  const sycl::float3 eye(ParseNumber<float>(argv[2]),
                         ParseNumber<float>(argv[3]),
                         ParseNumber<float>(argv[4]));
  const std::filesystem::path output = argc >= 6 ? argv[5] : "render.ppm";
  const auto samples = argc == 7 ? ParseNumber<std::size_t>(argv[6]) : 64;
  if (!samples) throw std::invalid_argument("Sample count must be positive");

  const auto geometry = rtrt::cases::LoadScene(path, true);
  auto scene = rtrt::cases::MakeScene(geometry);
  const auto bounds = [&] {
    const auto vertices = scene.vertices.get_host_access(sycl::read_only);
    return rtrt::bvh::AABB::FromVertices(
        { vertices.get_pointer(), vertices.size() });
  }();
  const auto extent = bounds.ub - bounds.lb;
  const auto center = bounds.lb + 0.5f * extent;
  const auto view = center - eye;
  const auto up = std::abs(view.y()) > 0.99f * sycl::length(view) ?
                      sycl::float3(0, 0, 1) :
                      sycl::float3(0, 1, 0);
  const rtrt::Camera camera(eye, center, 45.0f, up);
  const rtrt::BVH tree(scene, rtrt::BinnedSAH<12>, rtrt::DFSPool<>{});
  const rtrt::cases::DiffuseColors albedo(geometry, scene);
  sycl::queue queue;
  constexpr std::size_t width = 512, height = 512;
  const auto pixels =
      rtrt::cases::RenderDiffuse(scene,
                                 tree,
                                 albedo,
                                 camera,
                                 queue,
                                 width,
                                 height,
                                 samples,
                                 std::max(1e-6f, 1e-5f * sycl::length(extent)));
  rtrt::cases::WritePpm(output, pixels, width, height);
  std::cout << "Wrote " << output << '\n';
  return EXIT_SUCCESS;
} catch (const std::exception& error) {
  std::cerr << "render: " << error.what() << '\n';
  return EXIT_FAILURE;
}
