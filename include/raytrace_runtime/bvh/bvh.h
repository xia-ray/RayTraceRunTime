#pragma once

#include <cmath>
#include <deque>
#include <span>
#include <stdexcept>

#include "construction/aabb.h"
#include "construction/algorithm/some_alg.h"
#include "construction/order.h"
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
  BVH(Scene& scene,
      PartitionAlg&& algorithm,
      Pool pool,
      ConstructOrder order = ConstructOrder::DFSForward,
      Logger&& logger = {}) :
      pool_(std::move(pool)) {
    trace::Procedure procedure{ "bvh.build", logger };
    procedure.Log("triangles={} order={}",
                  scene.indices.size(),
                  order == ConstructOrder::DFSForward  ? "DFSForward" :
                  order == ConstructOrder::DFSBackward ? "DFSBackward" :
                                                         "BFS");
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
    if (scene.indices.empty()) return;
    {
      auto construction = procedure.Step("construct");
      switch (order) {
        case ConstructOrder::DFSBackward: {
          Node root = DFSBackwardConstruct(scene.indices,
                                           AABB::FromVertices(scene.vertices),
                                           scene,
                                           algorithm);
          root_ = pool_.AllocNode(-1);
          pool_[root_] = root;
          break;
        }
        case ConstructOrder::DFSForward: {
          root_ = pool_.AllocNode(-1);
          DFSForwardConstruct(root_,
                              scene.indices,
                              AABB::FromVertices(scene.vertices),
                              scene,
                              algorithm);
          break;
        }
        case ConstructOrder::BFS: {
          BFSConstruct(scene, algorithm);
          break;
        }
      }
    }
    assert(max_depth_ > 0);
    procedure.Log("nodes={} max_depth={}", NodeCnt(), max_depth_);
  }

  std::span<const Node> NodeRange(NodeIdx node_st, NodeIdx node_ed) const {
    return pool_.Range(node_st, node_ed);
  }
  std::int32_t NodeCnt() const {
    return pool_.NodeCnt();
  }

  NodeIdx RootIdx() const {
    return root_;
  }

  std::int32_t MaxDepth() const {
    return max_depth_;
  }

 private:
  Pool pool_;
  NodeIdx root_ = -1;
  std::int32_t max_depth_ = -1;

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
  Node DFSBackwardConstruct(std::span<sycl::int3> triangles,
                            AABB aabb,
                            const Scene& scene,
                            PartitionAlg& algorithm,
                            std::int32_t depth = 1) {
    assert(depth > 0);

    max_depth_ = std::max(max_depth_, depth);

    const std::int32_t tri_cnt = static_cast<int32_t>(triangles.size());
    if (tri_cnt < 3) { // leaf
      return Node{
        .lb = aabb.lb,
        .tri_st = static_cast<int32_t>(triangles.data() - scene.indices.data()),
        .ub = aabb.ub,
        .tri_cnt = tri_cnt,
      };
    }

    Partition partition = Split(triangles, scene, algorithm);
    const NodeIdx child_st = pool_.AllocChildren(-1);
    pool_[child_st] = DFSBackwardConstruct(triangles.first(partition.mid_idx),
                                           partition.l_aabb,
                                           scene,
                                           algorithm,
                                           depth + 1);
    pool_[child_st + 1] =
        DFSBackwardConstruct(triangles.subspan(partition.mid_idx),
                             partition.r_aabb,
                             scene,
                             algorithm,
                             depth + 1);
    return Node{
      .lb = aabb.lb,
      .child_st = child_st,
      .ub = aabb.ub,
      .tri_cnt = -1,
    };
  }

  template <SomePartitionAlg PartitionAlg>
  void DFSForwardConstruct(NodeIdx storage,
                           std::span<sycl::int3> triangles,
                           AABB aabb,
                           const Scene& scene,
                           PartitionAlg& algorithm,
                           std::int32_t depth = 1) {
    assert(depth > 0);

    max_depth_ = std::max(max_depth_, depth);

    const std::int32_t tri_cnt = static_cast<int32_t>(triangles.size());
    if (tri_cnt < 3) { // leaf
      pool_[storage] = Node{
        .lb = aabb.lb,
        .tri_st = static_cast<int32_t>(triangles.data() - scene.indices.data()),
        .ub = aabb.ub,
        .tri_cnt = tri_cnt,
      };
      return;
    }

    const NodeIdx child_st = pool_.AllocChildren(storage);
    pool_[storage] = Node{
      .lb = aabb.lb,
      .child_st = child_st,
      .ub = aabb.ub,
      .tri_cnt = -1,
    };
    Partition partition = Split(triangles, scene, algorithm);
    DFSForwardConstruct(child_st,
                        triangles.first(partition.mid_idx),
                        partition.l_aabb,
                        scene,
                        algorithm,
                        depth + 1);
    DFSForwardConstruct(child_st + 1,
                        triangles.subspan(partition.mid_idx),
                        partition.r_aabb,
                        scene,
                        algorithm,
                        depth + 1);
  }

  template <SomePartitionAlg PartitionAlg>
  void BFSConstruct(Scene& scene, PartitionAlg& algorithm) {
    struct QueueEle {
      std::span<sycl::int3> triangles;
      AABB aabb;
      NodeIdx storage;
      std::int32_t depth;
    };
    std::deque<QueueEle> queue;
    root_ = pool_.AllocNode(-1);
    queue.push_back(QueueEle{
        .triangles = scene.indices,
        .aabb = AABB::FromVertices(scene.vertices),
        .storage = root_,
        .depth = 1,
    });
    while (!queue.empty()) {
      auto [triangles, aabb, storage, depth] = queue.front();
      queue.pop_front();
      max_depth_ = std::max(max_depth_, depth);
      const std::int32_t tri_cnt = static_cast<int32_t>(triangles.size());
      if (tri_cnt < 3) { // leaf
        pool_[storage] = Node{
          .lb = aabb.lb,
          .tri_st =
              static_cast<int32_t>(triangles.data() - scene.indices.data()),
          .ub = aabb.ub,
          .tri_cnt = tri_cnt,
        };
        continue;
      }
      const NodeIdx child_st = pool_.AllocChildren(storage);
      pool_[storage] = Node{
        .lb = aabb.lb,
        .child_st = child_st,
        .ub = aabb.ub,
        .tri_cnt = -1,
      };
      Partition partition = Split(triangles, scene, algorithm);
      queue.push_back({ triangles.first(partition.mid_idx),
                        partition.l_aabb,
                        child_st,
                        depth + 1 });
      queue.push_back({ triangles.subspan(partition.mid_idx),
                        partition.r_aabb,
                        child_st + 1,
                        depth + 1 });
    }
  }
};

} // namespace rtrt::bvh
