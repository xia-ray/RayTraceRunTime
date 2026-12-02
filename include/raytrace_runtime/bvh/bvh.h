#pragma once

#include <cmath>
#include <deque>
#include <numeric>
#include <stdexcept>

#include "construction/aabb.h"
#include "construction/algorithm/some_alg.h"
#include "construction/order.h"
#include "construction/partition.h"
#include "pool/some_pool.h"
#include "raytrace_runtime/scene.h"

namespace rtrt::bvh {

template <SomePool Pool>
class BVH {
 public:
  template <SomePartitionAlg PartitionAlg>
  BVH(const Scene& scene,
      PartitionAlg&& algorithm,
      Pool pool,
      ConstructOrder order = ConstructOrder::DFSForward) :
      pool_(std::move(pool)) {
    if (scene.indices.size() > INT32_MAX / 2)
      throw std::length_error("Too many triangles");
    for (const auto& vertex : scene.vertices)
      for (int i = 0; i < 3; ++i)
        if (!std::isfinite(vertex[i]))
          throw std::invalid_argument("Nonfinite vertex");
    for (auto tri : scene.indices)
      for (int i = 0; i < 3; ++i)
        if (tri[i] < 0 || static_cast<size_t>(tri[i]) >= scene.vertices.size())
          throw std::invalid_argument("Invalid triangle index");
    triangle_ids_.resize(scene.indices.size());
    std::iota(triangle_ids_.begin(), triangle_ids_.end(), 0);
    if (triangle_ids_.empty()) return;
    switch (order) {
      case ConstructOrder::DFSBackward: {
        Node root = DFSBackwardConstruct(0,
                                         scene.indices.size(),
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
                            0,
                            scene.indices.size(),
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
    assert(max_depth_ > 0);
  }

  std::span<const Node> NodeRange(NodeIdx node_st, NodeIdx node_ed) const {
    return pool_.Range(node_st, node_ed);
  }
  // Leaf triangle ranges index this permutation of the input triangles.
  std::span<const int32_t> TriangleIds() const {
    return triangle_ids_;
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
  std::vector<int32_t> triangle_ids_;
  NodeIdx root_ = -1;
  std::int32_t max_depth_ = -1;

  template <SomePartitionAlg PartitionAlg>
  Partition Split(int32_t st,
                  int32_t ed,
                  const Scene& scene,
                  PartitionAlg& algorithm) {
    auto split = algorithm(st, ed, scene, std::span<int32_t>(triangle_ids_));
    if (split.mid_idx <= st || split.mid_idx >= ed)
      throw std::invalid_argument("Partition must produce two nonempty ranges");
    return split;
  }

  template <SomePartitionAlg PartitionAlg>
  Node DFSBackwardConstruct(std::int32_t tri_st,
                            std::int32_t tri_ed,
                            AABB aabb,
                            const Scene& scene,
                            PartitionAlg& algorithm,
                            std::int32_t depth = 1) {
    assert(0 <= tri_st && tri_st < tri_ed
           && static_cast<size_t>(tri_ed) <= scene.indices.size()
           && "Invalide triangle range.");
    assert(depth > 0);

    max_depth_ = std::max(max_depth_, depth);

    const std::int32_t tri_cnt = tri_ed - tri_st;
    if (tri_cnt < 3) { // leaf
      return Node{
        .lb = aabb.lb,
        .tri_st = tri_st,
        .ub = aabb.ub,
        .tri_cnt = tri_cnt,
      };
    }

    Partition partition = Split(tri_st, tri_ed, scene, algorithm);
    const NodeIdx child_st = pool_.AllocChildren(-1);
    pool_[child_st] = DFSBackwardConstruct(tri_st,
                                           partition.mid_idx,
                                           partition.l_aabb,
                                           scene,
                                           algorithm,
                                           depth + 1);
    pool_[child_st + 1] = DFSBackwardConstruct(partition.mid_idx,
                                               tri_ed,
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
                           std::int32_t tri_st,
                           std::int32_t tri_ed,
                           AABB aabb,
                           const Scene& scene,
                           PartitionAlg& algorithm,
                           std::int32_t depth = 1) {
    assert(0 <= tri_st && tri_st < tri_ed
           && static_cast<size_t>(tri_ed) <= scene.indices.size()
           && "Invalide triangle range.");
    assert(depth > 0);

    max_depth_ = std::max(max_depth_, depth);

    const std::int32_t tri_cnt = tri_ed - tri_st;
    if (tri_cnt < 3) { // leaf
      pool_[storage] = Node{
        .lb = aabb.lb,
        .tri_st = tri_st,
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
    Partition partition = Split(tri_st, tri_ed, scene, algorithm);
    DFSForwardConstruct(child_st,
                        tri_st,
                        partition.mid_idx,
                        partition.l_aabb,
                        scene,
                        algorithm,
                        depth + 1);
    DFSForwardConstruct(child_st + 1,
                        partition.mid_idx,
                        tri_ed,
                        partition.r_aabb,
                        scene,
                        algorithm,
                        depth + 1);
  }

  template <SomePartitionAlg PartitionAlg>
  void BFSConstruct(const Scene& scene, PartitionAlg& algorithm) {
    struct QueueEle {
      std::int32_t tri_st, tri_ed;
      AABB aabb;
      NodeIdx storage;
      std::int32_t depth;
    };
    std::deque<QueueEle> queue;
    root_ = pool_.AllocNode(-1);
    queue.push_back(QueueEle{
        .tri_st = 0,
        .tri_ed = static_cast<int32_t>(scene.indices.size()),
        .aabb = AABB::FromVertices(scene.vertices),
        .storage = root_,
        .depth = 1,
    });
    while (!queue.empty()) {
      auto [tri_st, tri_ed, aabb, storage, depth] = queue.front();
      queue.pop_front();
      max_depth_ = std::max(max_depth_, depth);
      const std::int32_t tri_cnt = tri_ed - tri_st;
      if (tri_cnt < 3) { // leaf
        pool_[storage] = Node{
          .lb = aabb.lb,
          .tri_st = tri_st,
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
      Partition partition = Split(tri_st, tri_ed, scene, algorithm);
      queue.push_back(
          { tri_st, partition.mid_idx, partition.l_aabb, child_st, depth + 1 });
      queue.push_back({ partition.mid_idx,
                        tri_ed,
                        partition.r_aabb,
                        child_st + 1,
                        depth + 1 });
    }
  }
};

} // namespace rtrt::bvh
