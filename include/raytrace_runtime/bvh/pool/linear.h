#pragma once

#include <memory>
#include <vector>

#include <sycl/buffer.hpp>
#include <sycl/sycl.hpp>

#include "some_pool.h"
#include <raytrace_runtime/bvh/node.h>

namespace rtrt::bvh {

template <typename HostAlloc = std::allocator<Node>>
class LinearPool {
 public:
  LinearPool(HostAlloc host_alloc = {}) : nodes_(host_alloc) {
  }

  NodeIdx AllocNode(NodeIdx parent) {
    NodeIdx node_idx = nodes_.size();
    nodes_.resize(nodes_.size() + 1);
    return node_idx;
  }

  NodeIdx AllocChildren(NodeIdx parent) {
    NodeIdx child_st = nodes_.size();
    nodes_.resize(nodes_.size() + 2);
    return child_st;
  }

  std::int32_t NodeCnt() const {
    return nodes_.size();
  }
  Node& operator[](NodeIdx node_idx) {
    return nodes_[node_idx];
  }

  std::span<const Node> Range(NodeIdx st, NodeIdx ed) const {
    assert(0 <= st && st <= ed && static_cast<size_t>(ed) <= nodes_.size()
           && "Invalid node range.");
    return std::span<const Node>{ nodes_.data() + st,
                                  static_cast<size_t>(ed - st) };
  }

 private:
  std::vector<Node, HostAlloc> nodes_; // paged nodes
};

static_assert(SomePool<LinearPool<>>);

} // namespace rtrt::bvh