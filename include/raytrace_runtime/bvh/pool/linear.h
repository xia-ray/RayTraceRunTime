#pragma once

#include <cassert>
#include <memory>
#include <vector>

#include "continuous_packed.h"
#include "raytrace_runtime/bvh/node.h"
#include "some_pool.h"

namespace rtrt::bvh {

template <typename HostAlloc = std::allocator<Node>>
class LinearPool {
 public:
  using PackedPool = ContinuousPackedPool<HostAlloc>;

  LinearPool(HostAlloc host_alloc = {}) : nodes_(host_alloc) {
  }

  NodeIdx AllocNode(NodeIdx parent) {
    NodeIdx node_idx = nodes_.size();
    nodes_.resize(nodes_.size() + 1);
    if (parent == -1) root_ = node_idx;
    return node_idx;
  }

  NodeIdx AllocChildren(NodeIdx parent) {
    NodeIdx child_st = nodes_.size();
    nodes_.resize(nodes_.size() + 2);
    return child_st;
  }

  Node& operator[](NodeIdx node_idx) {
    return nodes_[node_idx];
  }

  PackedPool Pack() const& {
    return PackedPool{
      std::vector<Node, HostAlloc>(nodes_, nodes_.get_allocator()), root_
    };
  }

  PackedPool Pack() && {
    return PackedPool{ std::move(nodes_), root_ };
  }

 private:
  std::vector<Node, HostAlloc> nodes_;
  NodeIdx root_ = -1;
};

static_assert(SomePool<LinearPool<>>);

} // namespace rtrt::bvh
