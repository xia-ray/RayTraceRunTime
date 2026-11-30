#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <sycl/sycl.hpp>
#include <sycl/sycl_span.hpp>
#include <vector>

#include "ray.h"

namespace rtrt {

class Scene {
 public:
  // Copies packed xyz positions and triangle index triples into owned buffers.
  Scene(sycl::span<float> vert_data, sycl::span<int32_t> idx_data) :
      vert_data_(sycl::range<1>(std::max(size_t{ 1 }, vert_data.size()))),
      idx_data_(sycl::range<1>(std::max(size_t{ 1 }, idx_data.size()))),
      triangle_count_(idx_data.size() / 3) {
    if (vert_data.size() % 3 != 0 || idx_data.size() % 3 != 0)
      throw std::invalid_argument(
          "Scene requires xyz positions and index triples");
    if (triangle_count_
        > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
      throw std::invalid_argument(
          "Too many triangles for RayIntersection::tri_idx");
    for (float value : vert_data)
      if (!std::isfinite(value))
        throw std::invalid_argument("Scene positions must be finite");
    for (int32_t index : idx_data)
      if (index < 0 || static_cast<size_t>(index) >= vert_data.size() / 3)
        throw std::invalid_argument("Scene vertex index out of range");
    auto vertices = vert_data_.get_host_access(sycl::write_only);
    auto indices = idx_data_.get_host_access(sycl::write_only);
    std::copy(vert_data.begin(), vert_data.end(), vertices.begin());
    std::copy(idx_data.begin(), idx_data.end(), indices.begin());
  }

  // Builds a balanced median-split BVH on the host. Safe to call again.
  void BuildBVH() {
    struct Bounds {
      sycl::float3 lower, upper, center;
    };
    const float infinity = std::numeric_limits<float>::infinity();
    std::vector<Bounds> bounds(triangle_count_);
    std::vector<int32_t> order(triangle_count_);
    std::iota(order.begin(), order.end(), int32_t{ 0 });
    auto vertices = vert_data_.get_host_access(sycl::read_only);
    auto indices = idx_data_.get_host_access(sycl::read_only);
    for (size_t t = 0; t < triangle_count_; ++t) {
      auto& b = bounds[t];
      b.lower = sycl::float3(infinity);
      b.upper = sycl::float3(-infinity);
      for (size_t c = 0; c < 3; ++c) {
        const size_t v = static_cast<size_t>(indices[3 * t + c]) * 3;
        const sycl::float3 p(vertices[v], vertices[v + 1], vertices[v + 2]);
        b.lower = sycl::fmin(b.lower, p);
        b.upper = sycl::fmax(b.upper, p);
      }
      b.center = b.lower * 0.5f + b.upper * 0.5f;
    }

    std::vector<BVHNode> nodes;
    // Preorder layout plus escape links allows traversal without a device
    // stack.
    auto build = [&](auto&& self, size_t first, size_t last) -> void {
      const size_t node_index = nodes.size();
      nodes.push_back({ sycl::float3(infinity),
                        sycl::float3(-infinity),
                        0,
                        first,
                        last - first });
      sycl::float3 center_min(infinity), center_max(-infinity);
      for (size_t i = first; i < last; ++i) {
        const auto& b = bounds[order[i]];
        nodes[node_index].lower = sycl::fmin(nodes[node_index].lower, b.lower);
        nodes[node_index].upper = sycl::fmax(nodes[node_index].upper, b.upper);
        center_min = sycl::fmin(center_min, b.center);
        center_max = sycl::fmax(center_max, b.center);
      }
      if (last - first > 4) {
        const auto extent = center_max - center_min;
        int axis = extent.y() > extent.x() ? 1 : 0;
        if (extent.z() > extent[axis]) axis = 2;
        const size_t middle = first + (last - first) / 2;
        std::nth_element(order.begin() + first,
                         order.begin() + middle,
                         order.begin() + last,
                         [&](int32_t a, int32_t b) {
                           return bounds[a].center[axis]
                                < bounds[b].center[axis];
                         });
        nodes[node_index].count = 0;
        self(self, first, middle);
        self(self, middle, last);
      }
      nodes[node_index].escape = nodes.size();
    };
    build(build, 0, triangle_count_);
    if (order.empty()) order.push_back(0);
    nodes_.emplace(nodes.begin(), nodes.end());
    triangle_order_.emplace(order.begin(), order.end());
  }

  // Nearest forward, two-sided hit. distance is t in position + t * direction
  // (world distance for unit directions). Misses have distance = tri_idx = -1
  // and zero position/normal. Builds lazily. Completes before returning, so all
  // input spans may be released on return.
  sycl::buffer<RayIntersection, 1> Trace(sycl::span<Ray> rays) {
    sycl::buffer<RayIntersection, 1> result{ sycl::range<1>(rays.size()) };
    if (rays.empty()) return result;
    if (!nodes_) BuildBVH();
    sycl::buffer<Ray, 1> ray_data{ rays.begin(), rays.end() };
    const size_t node_count = nodes_->size();
    const bool empty_scene = triangle_count_ == 0;
    queue_.submit([&](sycl::handler& handler) {
      auto vertices = vert_data_.get_access<sycl::access::mode::read>(handler);
      auto indices = idx_data_.get_access<sycl::access::mode::read>(handler);
      auto nodes = nodes_->get_access<sycl::access::mode::read>(handler);
      auto order =
          triangle_order_->get_access<sycl::access::mode::read>(handler);
      auto input = ray_data.get_access<sycl::access::mode::read>(handler);
      auto output = result.get_access<sycl::access::mode::write>(handler);
      handler.parallel_for(sycl::range<1>(rays.size()), [=](sycl::id<1> id) {
        RayIntersection hit{
          -1.0f, sycl::float3(0.0f), -1, sycl::float3(0.0f)
        };
        const Ray ray = input[id];
        bool valid = false;
        for (int axis = 0; axis < 3; ++axis) {
          if (!sycl::isfinite(ray.position[axis])
              || !sycl::isfinite(ray.direction[axis])) {
            output[id] = hit;
            return;
          }
          valid = valid || ray.direction[axis] != 0.0f;
        }
        if (!valid || empty_scene) {
          output[id] = hit;
          return;
        }
        float closest = std::numeric_limits<float>::infinity();
        size_t current = 0;
        while (current < node_count) {
          const BVHNode node = nodes[current];
          float near_t = 0.0f, far_t = closest;
          bool intersects = true;
          for (int axis = 0; axis < 3; ++axis) {
            const float origin = ray.position[axis],
                        direction = ray.direction[axis];
            // Explicit parallel handling avoids 0 * infinity at box boundaries.
            if (direction == 0.0f) {
              if (origin < node.lower[axis] || origin > node.upper[axis])
                intersects = false;
            } else {
              const float a = (node.lower[axis] - origin) / direction;
              const float b = (node.upper[axis] - origin) / direction;
              near_t = sycl::fmax(near_t, sycl::fmin(a, b));
              far_t = sycl::fmin(far_t, sycl::fmax(a, b));
              if (near_t > far_t) intersects = false;
            }
          }
          if (!intersects) {
            current = node.escape;
            continue;
          }
          if (node.count == 0) {
            ++current;
            continue;
          }
          for (size_t i = node.first; i < node.first + node.count; ++i) {
            const int32_t triangle = order[i];
            sycl::float3 p[3];
            for (size_t c = 0; c < 3; ++c) {
              const size_t v =
                  static_cast<size_t>(
                      indices[3 * static_cast<size_t>(triangle) + c])
                  * 3;
              p[c] =
                  sycl::float3(vertices[v], vertices[v + 1], vertices[v + 2]);
            }
            const auto e1 = p[1] - p[0], e2 = p[2] - p[0];
            const auto h = sycl::cross(ray.direction, e2);
            const float determinant = sycl::dot(e1, h);
            if (determinant == 0.0f)
              continue;  // Parallel or degenerate triangle.
            const auto s = ray.position - p[0];
            const float u = sycl::dot(s, h) / determinant;
            if (u < 0.0f || u > 1.0f) continue;
            const auto q = sycl::cross(s, e1);
            const float v = sycl::dot(ray.direction, q) / determinant;
            if (v < 0.0f || u + v > 1.0f) continue;
            const float t = sycl::dot(e2, q) / determinant;
            if (!sycl::isfinite(t) || t < 0.0f || t > closest) continue;
            if (t == closest && hit.tri_idx >= 0 && triangle >= hit.tri_idx)
              continue;
            closest = t;
            hit = { t,
                    ray.position + t * ray.direction,
                    triangle,
                    sycl::normalize(sycl::cross(e1, e2)) };
          }
          current = node.escape;
        }
        output[id] = hit;
      });
    });
    queue_.wait_and_throw();
    return result;
  }

 private:
  struct BVHNode {
    sycl::float3 lower, upper;
    size_t escape, first, count;
  };

  sycl::buffer<float, 1> vert_data_;
  sycl::buffer<int32_t, 1> idx_data_;
  size_t triangle_count_;
  std::optional<sycl::buffer<BVHNode, 1>> nodes_;
  std::optional<sycl::buffer<int32_t, 1>> triangle_order_;
  sycl::queue queue_;
};

}  // namespace rtrt
