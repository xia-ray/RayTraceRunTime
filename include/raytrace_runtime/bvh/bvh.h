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
    {
      auto validation = procedure.Step("validate");
      if (scene.indices.size() > INT32_MAX / 2)
        throw std::length_error("Too many triangles");
      for (const auto& vertex : scene.vertices)
        for (int i = 0; i < 3; ++i)
          if (!std::isfinite(vertex[i]))
            throw std::invalid_argument("Nonfinite vertex");
      for (auto tri : scene.indices)
        for (int i = 0; i < 3; ++i)
          if (tri[i] < 0
              || static_cast<size_t>(tri[i]) >= scene.vertices.size())
            throw std::invalid_argument("Invalid triangle index");
    }
    if (!scene.indices.empty()) {
      auto construction = procedure.Step("construct");
      const NodeIdx root = pool.AllocNode(-1);
      DFSForwardConstruct(pool,
                          root,
                          scene.indices,
                          AABB::FromVertices(scene.vertices),
                          scene,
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
                  const Scene& scene,
                  PartitionAlg& algorithm) {
    auto split = algorithm(scene.vertices, triangles);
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
                           const Scene& scene,
                           PartitionAlg& algorithm,
                           std::int32_t depth = 1) {
    assert(depth > 0);

    max_depth_ = std::max(max_depth_, depth);

    const std::int32_t tri_cnt = static_cast<int32_t>(triangles.size());
    if (tri_cnt < 3) { // leaf
      pool[storage] = Node{
        .lb = aabb.lb,
        .tri_st = static_cast<int32_t>(triangles.data() - scene.indices.data()),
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
    Partition partition = Split(triangles, scene, algorithm);
    DFSForwardConstruct(pool,
                        child_st,
                        triangles.first(partition.mid_idx),
                        partition.l_aabb,
                        scene,
                        algorithm,
                        depth + 1);
    DFSForwardConstruct(pool,
                        child_st + 1,
                        triangles.subspan(partition.mid_idx),
                        partition.r_aabb,
                        scene,
                        algorithm,
                        depth + 1);
  }
};

} // namespace rtrt::bvh
