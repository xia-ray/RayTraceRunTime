#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <sycl/sycl.hpp>
#include <sycl/sycl_span.hpp>
#include <utility>
#include <vector>

#include "allocator/default.h"
#include "ray.h"

namespace rtrt {

// DeviceAlloc provides Alloc<T>(int64_t) and Free<T>(void*) for device USM on
// the context's first device. HostAlloc is a standard C++ allocator used for
// buffer host storage and BVH build scratch space. Allocator copies/rebinds
// should share tracking state.
template <typename DeviceAlloc = DeviceAllocator,
          typename HostAlloc = std::allocator<std::byte>>
class Scene {
 public:
  template <typename T>
  using HostAllocatorFor =
      typename std::allocator_traits<HostAlloc>::template rebind_alloc<T>;

  template <typename T>
  using Buffer = sycl::buffer<T, 1, HostAllocatorFor<T>>;

  // Copies packed xyz positions and triangle index triples into owned buffers.
  Scene(const sycl::context& context,
        sycl::span<float> vert_data,
        sycl::span<int32_t> idx_data) :
      Scene(context, vert_data, idx_data, DeviceAlloc(context)) {
  }

  // The supplied allocator must allocate USM in this context, on its first
  // device. The context is retained by value; its caller may release it.
  Scene(const sycl::context& context,
        sycl::span<float> vert_data,
        sycl::span<int32_t> idx_data,
        const DeviceAlloc& allocator,
        const HostAlloc& host_allocator = HostAlloc{}) :
      context_(context),
      queue_(context_, context_.get_devices().front()),
      allocator_(allocator),
      host_allocator_(host_allocator),
      vert_data_(sycl::range<1>(std::max(size_t{ 1 }, vert_data.size())),
                 HostAllocatorFor<float>(host_allocator_)),
      idx_data_(sycl::range<1>(std::max(size_t{ 1 }, idx_data.size())),
                HostAllocatorFor<int32_t>(host_allocator_)),
      triangle_count_(idx_data.size() / 3),
      nodes_(nullptr, DeviceDeleter<BVHNode>{ allocator_ }),
      triangle_order_(nullptr, DeviceDeleter<int32_t>{ allocator_ }) {
    if (!queue_.get_device().has(sycl::aspect::usm_device_allocations))
      throw std::invalid_argument(
          "Context's first device does not support device USM");
    if (vert_data.size() % 3 != 0 || idx_data.size() % 3 != 0)
      throw std::invalid_argument(
          "Scene requires xyz positions and index triples");
    if (idx_data.size() / 3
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
    std::vector<Bounds, HostAllocatorFor<Bounds>> bounds(
        triangle_count_, HostAllocatorFor<Bounds>(host_allocator_));
    std::vector<int32_t, HostAllocatorFor<int32_t>> order(
        triangle_count_, HostAllocatorFor<int32_t>(host_allocator_));
    std::vector<BVHNode, HostAllocatorFor<BVHNode>> nodes{
      HostAllocatorFor<BVHNode>(host_allocator_)
    };
    auto vertices = vert_data_.get_host_access(sycl::read_only);
    auto indices = idx_data_.get_host_access(sycl::read_only);
    const float infinity = std::numeric_limits<float>::infinity();
    std::iota(order.begin(), order.end(), int32_t{ 0 });
    for (size_t t = 0; t < bounds.size(); ++t) {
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
    build(build, 0, bounds.size());
    if (order.empty()) order.push_back(0);
    // Keep the previous BVH usable if allocation or upload fails.
    auto new_nodes = Allocate<BVHNode>(nodes.size());
    auto new_order = Allocate<int32_t>(order.size());
    queue_.memcpy(new_nodes.get(), nodes.data(), nodes.size() * sizeof(BVHNode))
        .wait_and_throw();
    queue_.memcpy(new_order.get(), order.data(), order.size() * sizeof(int32_t))
        .wait_and_throw();
    nodes_ = std::move(new_nodes);
    triangle_order_ = std::move(new_order);
    node_count_ = nodes.size();
  }

  // Nearest forward, two-sided hit. distance is t in position + t * direction
  // (world distance for unit directions). Misses have distance = tri_idx = -1
  // and zero position/normal. Builds lazily. Completes before returning, so all
  // input spans may be released on return.
  Buffer<RayIntersection> Trace(sycl::span<Ray> rays) {
    Buffer<RayIntersection> result{ sycl::range<1>(rays.size()),
                                    HostAllocatorFor<RayIntersection>(
                                        host_allocator_) };
    if (rays.empty()) return result;
    if (!nodes_) BuildBVH();
    Buffer<Ray> ray_data{ rays.begin(),
                          rays.end(),
                          HostAllocatorFor<Ray>(host_allocator_) };
    const size_t node_count = node_count_;
    const BVHNode* nodes = nodes_.get();
    const int32_t* order = triangle_order_.get();
    const bool empty_scene = triangle_count_ == 0;
    queue_.submit([&](sycl::handler& handler) {
      auto vertices =
          vert_data_.template get_access<sycl::access::mode::read>(handler);
      auto indices =
          idx_data_.template get_access<sycl::access::mode::read>(handler);
      auto input =
          ray_data.template get_access<sycl::access::mode::read>(handler);
      auto output =
          result.template get_access<sycl::access::mode::write>(handler);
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
  template <typename T>
  struct DeviceDeleter {
    DeviceAlloc allocator;
    void operator()(T* pointer) {
      if (pointer) allocator.template Free<T>(pointer);
    }
  };

  template <typename T>
  using DeviceStorage = std::unique_ptr<T, DeviceDeleter<T>>;

  template <typename T>
  DeviceStorage<T> Allocate(size_t count) {
    if (count > static_cast<size_t>(std::numeric_limits<int64_t>::max()))
      throw std::bad_alloc{};
    // Construct the deleter before allocating so a throwing allocator copy
    // cannot leak an allocation.
    DeviceStorage<T> storage(nullptr, DeviceDeleter<T>{ allocator_ });
    storage.reset(allocator_.template Alloc<T>(static_cast<int64_t>(count)));
    if (!storage) throw std::bad_alloc{};
    return storage;
  }

  struct BVHNode {
    sycl::float3 lower, upper;
    size_t escape, first, count;
  };

  sycl::context context_;
  sycl::queue queue_;
  DeviceAlloc allocator_;
  HostAlloc host_allocator_;
  Buffer<float> vert_data_;
  Buffer<int32_t> idx_data_;
  size_t triangle_count_;
  DeviceStorage<BVHNode> nodes_;
  DeviceStorage<int32_t> triangle_order_;
  size_t node_count_ = 0;
};

}  // namespace rtrt
