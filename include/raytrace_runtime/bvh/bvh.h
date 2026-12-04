#pragma once

#include <cmath>
#include <span>
#include <stdexcept>
#include <utility>

#include "construction/aabb.h"
#include "construction/algorithm/some_alg.h"
#include "construction/partition.h"
#include "pool/some_pool.h"
#include "raytrace_runtime/scene.h"
#include "raytrace_runtime/trace/procedure.h"

namespace rtrt::bvh {

template <SomePool Pool>
class BVH {
 public:
  template <SomePartitionAlg PartitionAlg,
            trace::SomeLogger Logger = trace::NullLogger>
  BVH(Scene& scene, PartitionAlg&& algorithm, Pool pool, Logger&& logger = {}) :
      packed_(Build(scene, algorithm, pool, logger)) {
  }

  std::span<const Node> NodeRange(NodeIdx node_st, NodeIdx node_ed) const {
    return packed_.Range(node_st, node_ed);
  }
  // Exposes layout metadata for schedulers that cooperate with a packing pool.
  const typename Pool::PackedPool& Packed() const {
    return packed_;
  }
  std::int32_t NodeCnt() const {
    return packed_.NodeCnt();
  }

  NodeIdx RootIdx() const {
    return packed_.RootIdx();
  }

  std::int32_t MaxDepth() const {
    return max_depth_;
  }

 private:
  std::int32_t max_depth_ = -1;
  typename Pool::PackedPool packed_;

  template <SomePartitionAlg PartitionAlg, trace::SomeLogger Logger>
  typename Pool::PackedPool Build(Scene& scene,
                                  PartitionAlg& algorithm,
                                  Pool& pool,
                                  Logger& logger) {
    trace::Procedure procedure{ "bvh.build", logger };
    procedure.Log("triangles={}", scene.indices.size());
    auto vertex_access = scene.vertices.get_host_access(sycl::read_only);
    auto index_access = scene.indices.get_host_access(sycl::read_write);
    const std::span<const sycl::float3> vertices(vertex_access.get_pointer(),
                                                 vertex_access.size());
    const std::span<sycl::int3> indices(index_access.get_pointer(),
                                        index_access.size());
    {
      auto validation = procedure.Step("validate");
      if (scene.indices.size() > INT32_MAX / 2)
        throw std::length_error("Too many triangles");
      for (const auto& vertex : vertices)
        for (int i = 0; i < 3; ++i)
          if (!std::isfinite(vertex[i]))
            throw std::invalid_argument("Nonfinite vertex");
      for (auto tri : indices)
        for (int i = 0; i < 3; ++i)
          if (tri[i] < 0 || static_cast<size_t>(tri[i]) >= vertices.size())
            throw std::invalid_argument("Invalid triangle index");
    }
    if (!indices.empty()) {
      auto construction = procedure.Step("construct");
      const NodeIdx root = pool.AllocNode(-1);
      DFSForwardConstruct(pool,
                          root,
                          indices,
                          AABB::FromVertices(vertices),
                          vertices,
                          indices.data(),
                          algorithm);
      assert(max_depth_ > 0);
    }
    auto packed = [&] {
      auto packing = procedure.Step("pack");
      return std::move(pool).Pack();
    }();
    procedure.Log("nodes={} max_depth={}", packed.NodeCnt(), max_depth_);
    return packed;
  }

  template <SomePartitionAlg PartitionAlg>
  Partition Split(std::span<sycl::int3> triangles,
                  std::span<const sycl::float3> vertices,
                  PartitionAlg& algorithm) {
    auto split = algorithm(vertices, triangles);
    if (split.mid_idx <= 0
        || static_cast<size_t>(split.mid_idx) >= triangles.size())
      throw std::invalid_argument("Partition must produce two nonempty ranges");
    return split;
  }

  template <SomePartitionAlg PartitionAlg>
  void DFSForwardConstruct(Pool& pool,
                           NodeIdx storage,
                           std::span<sycl::int3> triangles,
                           AABB aabb,
                           std::span<const sycl::float3> vertices,
                           const sycl::int3* index_base,
                           PartitionAlg& algorithm,
                           std::int32_t depth = 1) {
    assert(depth > 0);

    max_depth_ = std::max(max_depth_, depth);

    const std::int32_t tri_cnt = static_cast<int32_t>(triangles.size());
    if (tri_cnt < 3) { // leaf
      pool[storage] = Node{
        .lb = aabb.lb,
        .tri_st = static_cast<int32_t>(triangles.data() - index_base),
        .ub = aabb.ub,
        .tri_cnt = tri_cnt,
      };
      return;
    }

    const NodeIdx child_st = pool.AllocChildren(storage);
    pool[storage] = Node{
      .lb = aabb.lb,
      .child_st = child_st,
      .ub = aabb.ub,
      .tri_cnt = -1,
    };
    Partition partition = Split(triangles, vertices, algorithm);
    DFSForwardConstruct(pool,
                        child_st,
                        triangles.first(partition.mid_idx),
                        partition.l_aabb,
                        vertices,
                        index_base,
                        algorithm,
                        depth + 1);
    DFSForwardConstruct(pool,
                        child_st + 1,
                        triangles.subspan(partition.mid_idx),
                        partition.r_aabb,
                        vertices,
                        index_base,
                        algorithm,
                        depth + 1);
  }
};

} // namespace rtrt::bvh
