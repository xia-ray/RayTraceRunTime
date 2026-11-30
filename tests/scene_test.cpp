#include "raytrace_runtime/scene.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
void Check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

bool Near(float a, float b) {
  return std::abs(a - b) < 1.0e-5f;
}

void CheckMiss(const rtrt::RayIntersection& hit) {
  Check(hit.distance == -1.0f && hit.tri_idx == -1, "Incorrect miss sentinel");
  Check(sycl::length(hit.hit_pos) == 0.0f && sycl::length(hit.normal) == 0.0f,
        "Miss fields must be initialized");
}

void BasicHits() {
  // Far triangle first: the returned index must refer to the original order.
  std::vector<float> vertices = { -1, -1, -2, 1, -1, -2, 0, 1, -2,
                                  -1, -1, 0,  1, -1, 0,  0, 1, 0 };
  std::vector<int32_t> indices = { 0, 1, 2, 3, 4, 5 };
  rtrt::Scene scene{ sycl::span<float>(vertices),
                     sycl::span<int32_t>(indices) };
  // Scene owns a copy; changing and releasing the source must be safe.
  vertices.assign(1000, 99.0f);
  indices.clear();
  indices.shrink_to_fit();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::vector<rtrt::Ray> rays = {
    {   { 0, 0, 2 }, { 0, 0, -1 } }, // nearest
    {   { 0, 0, 2 }, { 0, 0, -2 } }, // non-unit direction
    {  { 0, 0, -1 },  { 0, 0, 1 } }, // back face
    {   { 0, 0, 0 }, { 0, 0, -1 } }, // on surface
    {   { 0, 0, 2 },  { 0, 0, 1 } }, // away
    {   { 3, 0, 2 }, { 0, 0, -1 } }, // parallel to and outside x slab
    {   { 0, 0, 2 },  { 1, 0, 0 } }, // parallel to triangle
    {   { 0, 0, 2 },  { 0, 0, 0 } }, // invalid
    { { nan, 0, 2 }, { 0, 0, -1 } },
    { { -1, -1, 2 }, { 0, 0, -1 } }
  }; // exactly on box boundary/vertex
  for (int pass = 0; pass < 2; ++pass) {
    if (pass) scene.BuildBVH();
    auto result = scene.Trace(sycl::span<rtrt::Ray>(rays));
    auto hits = result.get_host_access(sycl::read_only);
    for (size_t i :
         { size_t{ 0 }, size_t{ 1 }, size_t{ 2 }, size_t{ 3 }, size_t{ 9 } }) {
      Check(hits[i].tri_idx == 1, "Nearest triangle index incorrect");
      Check(Near(hits[i].hit_pos.z(), 0.0f), "Hit position incorrect");
      Check(Near(hits[i].normal.z(), 1.0f), "Geometric normal incorrect");
    }
    Check(Near(hits[0].distance, 2) && Near(hits[1].distance, 1)
              && Near(hits[2].distance, 1) && Near(hits[3].distance, 0),
          "Ray parameter incorrect");
    for (size_t i = 4; i < 9; ++i) CheckMiss(hits[i]);
  }
}

void GridTraversal() {
  std::vector<float> vertices;
  std::vector<int32_t> indices;
  std::vector<rtrt::Ray> rays;
  // Separated triangles with varying heights, inserted in reverse spatial
  // order.
  for (int y = 7; y >= 0; --y) {
    for (int x = 7; x >= 0; --x) {
      const auto base = static_cast<int32_t>(vertices.size() / 3);
      const float px = 3.0f * x, py = 3.0f * y,
                  z = static_cast<float>((x + y) % 3);
      vertices.insert(vertices.end(),
                      { px, py, z, px + 1, py, z, px, py + 1, z });
      indices.insert(indices.end(), { base, base + 1, base + 2 });
      rays.push_back({
          { px + 0.2f, py + 0.2f,  5 },
          {         0,         0, -1 }
      });
    }
  }
  // Degenerate triangle must never produce a hit.
  indices.insert(indices.end(), { 0, 0, 0 });
  rtrt::Scene scene{ sycl::span<float>(vertices),
                     sycl::span<int32_t>(indices) };
  scene.BuildBVH();
  auto result = scene.Trace(sycl::span<rtrt::Ray>(rays));
  auto hits = result.get_host_access(sycl::read_only);
  for (size_t i = 0; i < rays.size(); ++i) {
    Check(hits[i].tri_idx == static_cast<int32_t>(i),
          "BVH traversal lost original triangle ID");
    Check(Near(hits[i].distance, 5.0f - vertices[9 * i + 2]),
          "BVH hit distance incorrect");
  }
}

void EmptyAndInvalid() {
  std::vector<float> vertices;
  std::vector<int32_t> indices;
  rtrt::Scene empty{ sycl::span<float>(vertices),
                     sycl::span<int32_t>(indices) };
  std::vector<rtrt::Ray> rays = {
    { { 0, 0, 1 }, { 0, 0, -1 } }
  };
  auto result = empty.Trace(sycl::span<rtrt::Ray>(rays));
  {
    auto hits = result.get_host_access(sycl::read_only);
    CheckMiss(hits[0]);
  }
  rays.clear();
  Check(empty.Trace(sycl::span<rtrt::Ray>(rays)).size() == 0,
        "Empty ray result size incorrect");
  auto rejected = [&] {
    try {
      rtrt::Scene invalid{ sycl::span<float>(vertices),
                           sycl::span<int32_t>(indices) };
    } catch (const std::invalid_argument&) { return true; }
    return false;
  };
  vertices = { 0, 0 };
  Check(rejected(), "Malformed positions accepted");
  vertices = { 0, 0, 0 };
  indices = { 0, 0 };
  Check(rejected(), "Malformed indices accepted");
  indices = { 0, 0, 1 };
  Check(rejected(), "Out-of-range index accepted");
  indices = { 0, 0, -1 };
  Check(rejected(), "Negative index accepted");
  indices = { 0, 0, 0 };
  vertices[0] = std::numeric_limits<float>::infinity();
  Check(rejected(), "Nonfinite position accepted");
}
} // namespace

int main() {
  try {
    BasicHits();
    GridTraversal();
    EmptyAndInvalid();
    std::cout << "Scene checks passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
