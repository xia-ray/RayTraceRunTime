#pragma once

#include <cassert>
#include <deque>
#include <memory>
#include <utility>
#include <vector>

#include "continuous_packed.h"

namespace rtrt::bvh {

enum class PackOrder : bool {
  DFS,
  BFS,
};

template <PackOrder Order, typename HostAlloc = std::allocator<Node>>
class TreePool {
 public:
  using PackedPool = ContinuousPackedPool<HostAlloc>;

  TreePool(HostAlloc host_alloc = {}) :
      host_alloc_(host_alloc), entries_(RebindAlloc<Entry>(host_alloc)) {
  }

  NodeIdx AllocNode(NodeIdx parent) {
    const auto idx = static_cast<NodeIdx>(entries_.size());
    entries_.push_back(Entry{ .parent = parent });
    if (parent == -1) root_ = idx;
    return idx;
  }

  NodeIdx AllocChildren(NodeIdx parent) {
    const auto first = static_cast<NodeIdx>(entries_.size());
    entries_.resize(entries_.size() + 2, Entry{ .parent = parent });
    return first;
  }

  Node& operator[](NodeIdx idx) {
    return entries_[idx].node;
  }

  PackedPool Pack() const {
    std::vector<Node, HostAlloc> packed(host_alloc_);
    if (entries_.empty()) return PackedPool{ std::move(packed), -1 };
    assert(root_ >= 0);
    packed.reserve(entries_.size());
    const RebindAlloc<NodeIdx> idx_alloc(host_alloc_);
    std::vector<NodeIdx, RebindAlloc<NodeIdx>> new_index(
        entries_.size(), -1, idx_alloc);
    std::deque<NodeIdx, RebindAlloc<NodeIdx>> pending(idx_alloc);

    const auto append = [&](NodeIdx old) {
      new_index[old] = static_cast<NodeIdx>(packed.size());
      packed.push_back(entries_[old].node);
    };
    const auto enqueue_children = [&](NodeIdx old) {
      const auto& node = entries_[old].node;
      if (node.tri_cnt < 0) pending.push_back(node.child_st);
    };

    append(root_);
    enqueue_children(root_);
    while (!pending.empty()) {
      NodeIdx first;
      if constexpr (Order == PackOrder::DFS) {
        first = pending.back();
        pending.pop_back();
      } else {
        first = pending.front();
        pending.pop_front();
      }

      // Emit siblings together, then patch the already packed parent.
      const NodeIdx parent = entries_[first].parent;
      assert(parent >= 0 && new_index[parent] >= 0);
      assert(entries_[first + 1].parent == parent);
      packed[new_index[parent]].child_st = static_cast<NodeIdx>(packed.size());
      append(first);
      append(first + 1);
      if constexpr (Order == PackOrder::DFS) {
        enqueue_children(first + 1);
        enqueue_children(first);
      } else {
        enqueue_children(first);
        enqueue_children(first + 1);
      }
    }
    assert(packed.size() == entries_.size());
    return PackedPool{ std::move(packed), 0 };
  }

 private:
  struct Entry {
    Node node{};
    NodeIdx parent;
  };

  template <typename T>
  using RebindAlloc =
      typename std::allocator_traits<HostAlloc>::template rebind_alloc<T>;

  HostAlloc host_alloc_;
  std::vector<Entry, RebindAlloc<Entry>> entries_;
  NodeIdx root_ = -1;
};

template <typename HostAlloc = std::allocator<Node>>
using DFSPool = TreePool<PackOrder::DFS, HostAlloc>;
static_assert(SomePool<DFSPool<>>);

template <typename HostAlloc = std::allocator<Node>>
using BFSPool = TreePool<PackOrder::BFS, HostAlloc>;
static_assert(SomePool<BFSPool<>>);

} // namespace rtrt::bvh
