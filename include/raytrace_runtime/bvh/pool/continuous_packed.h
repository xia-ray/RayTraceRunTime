#pragma once

#include <cassert>
#include <memory>
#include <utility>
#include <vector>

#include "raytrace_runtime/bvh/node.h"
#include "some_pool.h"

namespace rtrt::bvh {

/**
 * A packed pool with nodes stored in continuous memory.
 */
template <typename HostAlloc = std::allocator<Node>>
class ContinuousPackedPool {
 public:
  ContinuousPackedPool(std::vector<Node, HostAlloc> nodes, NodeIdx root) :
      nodes_(std::move(nodes)), root_(root) {
  }

  NodeIdx RootIdx() const {
    return root_;
  }

  std::int32_t NodeCnt() const {
    return nodes_.size();
  }

  std::span<const Node> Range(NodeIdx st, NodeIdx ed) const {
    assert(0 <= st && st <= ed && ed <= NodeCnt() && "Invalid node range.");
    return std::span<const Node>{ nodes_ }.subspan(st, ed - st);
  }

 private:
  std::vector<Node, HostAlloc> nodes_;
  NodeIdx root_;
};

static_assert(SomePackedPool<ContinuousPackedPool<>>);

} // namespace rtrt::bvh
