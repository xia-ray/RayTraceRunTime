#pragma once

#include <limits>
#include <vector>

#include <sycl/access/access.hpp>
#include <sycl/handler.hpp>
#include <sycl/item.hpp>
#include <sycl/queue.hpp>

#include "config.h"
#include "mem_scheduler/some_mem_scheduler.h"
#include "raytrace_runtime/bvh/bvh.h"
#include "raytrace_runtime/bvh/page.h"
#include "raytrace_runtime/bvh/pool/some_pool.h"
#include "raytrace_runtime/ray.h"
#include "raytrace_runtime/trace/procedure.h"
#include "state.h"

namespace rtrt::bvh::traverse {

inline bool ValidRay(const Ray& ray) {
  bool nonzero = false;
  for (int axis = 0; axis < 3; ++axis) {
    if (!sycl::isfinite(ray.position[axis])
        || !sycl::isfinite(ray.direction[axis]))
      return false;
    nonzero = nonzero || ray.direction[axis] != 0;
  }
  return nonzero;
}

// Nearest forward ray parameter, or infinity on a miss. Zero direction
// components require an explicit slab check to avoid 0 * infinity on slab
// boundaries.
inline float RayAABBIntersect(const Ray& ray, const AABB& box) {
  float near_t = 0, far_t = std::numeric_limits<float>::infinity();
  for (int axis = 0; axis < 3; ++axis) {
    if (ray.direction[axis] == 0) {
      if (ray.position[axis] < box.lb[axis]
          || ray.position[axis] > box.ub[axis])
        return std::numeric_limits<float>::infinity();
    } else {
      const float a = (box.lb[axis] - ray.position[axis]) / ray.direction[axis];
      const float b = (box.ub[axis] - ray.position[axis]) / ray.direction[axis];
      near_t = sycl::fmax(near_t, sycl::fmin(a, b));
      far_t = sycl::fmin(far_t, sycl::fmax(a, b));
      if (near_t > far_t) return std::numeric_limits<float>::infinity();
    }
  }
  return near_t;
}
template <class Vertices, class Indices>
inline void IntersectTriangle(const Ray& ray,
                              int32_t triangle,
                              const Vertices& vertices,
                              const Indices& indices,
                              RayIntersection& hit) {
  const auto corners = indices[triangle];
  const auto a = vertices[corners.x()];
  const auto e1 = vertices[corners.y()] - a;
  const auto e2 = vertices[corners.z()] - a;
  const auto p = sycl::cross(ray.direction, e2);
  const float determinant = sycl::dot(e1, p);
  if (determinant == 0 || !sycl::isfinite(determinant)) return;
  const auto relative = ray.position - a;
  const float u = sycl::dot(relative, p) / determinant;
  if (!(u >= 0 && u <= 1)) return;
  const auto q = sycl::cross(relative, e1);
  const float v = sycl::dot(ray.direction, q) / determinant;
  if (!(v >= 0 && u + v <= 1)) return;
  const float distance = sycl::dot(e2, q) / determinant;
  if (!(distance >= 0) || !sycl::isfinite(distance)) return;
  if (distance > hit.distance
      || (distance == hit.distance && triangle >= hit.tri_idx))
    return;
  const auto normal = sycl::cross(e1, e2);
  const float scale =
      sycl::fmax(sycl::fabs(normal.x()),
                 sycl::fmax(sycl::fabs(normal.y()), sycl::fabs(normal.z())));
  if (!(scale > 0) || !sycl::isfinite(scale)) return;
  hit = { distance,
          ray.position + distance * ray.direction,
          triangle,
          sycl::normalize(normal / scale) };
}
template <Config kConfig,
          SomeMemScheduler MemScheduler,
          SomePool Pool,
          trace::SomeLogger Logger = trace::NullLogger>
std::vector<RayIntersection> Traverse(std::span<const Ray> rays,
                                      const Scene& scene,
                                      const BVH<Pool>& bvh,
                                      sycl::queue& queue,
                                      MemScheduler&& mem_scheduler,
                                      Logger&& logger = {}) {
  trace::Procedure procedure{ "bvh.traverse", logger };
  if (rays.empty()) return {};
  if (rays.size() > INT32_MAX) throw std::length_error("Too many rays");
  if (bvh.NodeCnt() == 0) return std::vector<RayIntersection>(rays.size());
  const auto page_capacity = PageCapacity(kConfig, bvh.NodeCnt());
  procedure.Log("rays={} nodes={} page_capacity_nodes={}",
                rays.size(),
                bvh.NodeCnt(),
                page_capacity);
  State state{ rays, bvh };
  Page page{ page_capacity, queue };
  sycl::buffer<sycl::float3> vertices(scene.vertices.begin(),
                                      scene.vertices.end());
  sycl::buffer<sycl::int3> indices(scene.indices.begin(), scene.indices.end());
  const size_t depth = bvh.MaxDepth();
  while (state.candidates_.size()) {
    auto pass = procedure.Step("pass");
    const auto selected = [&] {
      auto phase = pass.Step("select_page");
      return mem_scheduler.SelectNextPage(state);
    }();
    if (selected < 0 || selected > (bvh.NodeCnt() - 1) / page_capacity)
      throw std::out_of_range("Invalid page selected");
    const NodeIdx first = selected * page_capacity;
    const NodeIdx end = first + std::min(page_capacity, bvh.NodeCnt() - first);
    {
      auto phase = pass.Step("load_page");
      page.Load(bvh.NodeRange(first, end));
    }
    const Node* nodes = page.data();
    const size_t count = state.candidates_.size();
    sycl::buffer<NodeIdx, 2> new_cands(sycl::range<2>{ count, depth });
    sycl::buffer<size_t> new_counts{ sycl::range<1>(count) };
    sycl::buffer<RayIntersection> new_hits{ sycl::range<1>(count) };
    {
      auto phase = pass.Step("trace_page");
      queue
          .submit([&](sycl::handler& handle) {
            sycl::accessor rays{ state.rays_, handle, sycl::read_only };
            sycl::accessor candidates{ state.candidates_,
                                       handle,
                                       sycl::read_only };
            sycl::accessor closest{ state.intersections_,
                                    handle,
                                    sycl::read_only };
            sycl::accessor vert{ vertices, handle, sycl::read_only };
            sycl::accessor idx{ indices, handle, sycl::read_only };
            sycl::accessor stacks{ new_cands, handle, sycl::read_write };
            sycl::accessor counts{ new_counts, handle, sycl::write_only };
            sycl::accessor hits{ new_hits, handle, sycl::write_only };
            handle.parallel_for(sycl::range<1>(count), [=](sycl::id<1> tid) {
              const auto candidate = candidates[tid];
              const Ray ray = rays[candidate.ray_idx];
              auto hit = closest[candidate.ray_idx];
              size_t size = ValidRay(ray) ? 1 : 0;
              auto stack = stacks[tid[0]];
              stack[0] = candidate.node_idx;
              while (size) {
                NodeIdx id = stack[size - 1];
                if (id < first || id >= end) break;
                --size;
                const Node node = nodes[id - first];
                const float dist = RayAABBIntersect(ray, { node.lb, node.ub });
                if (!sycl::isfinite(dist) || dist > hit.distance) continue;
                if (node.tri_cnt > 0) {
                  for (int32_t i = 0; i < node.tri_cnt; ++i)
                    IntersectTriangle(ray, node.tri_st + i, vert, idx, hit);
                } else {
                  stack[size++] = node.child_st + 1;
                  stack[size++] = node.child_st;
                }
              }
              counts[tid] = size;
              hits[tid] = hit;
            });
          })
          .wait_and_throw();
    }

    std::vector<Candidate> next;
    size_t on_page_count = 0;
    {
      auto phase = pass.Step("compact");
      auto input = state.candidates_.get_host_access(sycl::read_only);
      auto closest = state.intersections_.get_host_access(sycl::read_write);
      auto stacks = new_cands.get_host_access(sycl::read_only);
      auto counts = new_counts.get_host_access(sycl::read_only);
      auto hits = new_hits.get_host_access(sycl::read_only);
      for (size_t i = 0; i < count; ++i) {
        const auto candidate = input[i];
        on_page_count +=
            first <= candidate.node_idx && candidate.node_idx < end;
        auto& best = closest[candidate.ray_idx];
        const auto hit = hits[i];
        if (hit.distance < best.distance
            || (hit.distance == best.distance && hit.tri_idx < best.tri_idx))
          best = hit;
        // An off-page input already appears in its output stack.
        for (size_t j = counts[i]; j > 0; --j)
          next.push_back({ candidate.ray_idx, stacks[i][j - 1] });
      }
      if (on_page_count == 0)
        throw std::logic_error(
            "Scheduler selected a page without pending work");
    }
    pass.Log("page={} page_nodes={} candidates={} on_page={} next={}",
             selected,
             end - first,
             count,
             on_page_count,
             next.size());
    if (next.empty()) break;
    state.candidates_ = sycl::buffer<Candidate>(next.begin(), next.end());
  }
  auto hits = state.intersections_.get_host_access(sycl::read_only);
  return { hits.begin(), hits.end() };
}
} // namespace rtrt::bvh::traverse
