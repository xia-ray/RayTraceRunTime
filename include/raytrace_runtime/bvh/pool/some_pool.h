#pragma once

#include <concepts>
#include <cstdint>
#include <span>
#include <utility>

#include <raytrace_runtime/bvh/node.h>

namespace rtrt::bvh {

template <typename T>
concept SomePackedPool = requires(const T& pool, NodeIdx first, NodeIdx end) {
  { pool.NodeCnt() } -> std::same_as<std::int32_t>;
  { pool.RootIdx() } -> std::same_as<NodeIdx>;
  { pool.Range(first, end) } -> std::same_as<std::span<const Node>>;
};

// AllocNode(-1) reserves the root. Pack may renumber nodes, but must expose
// a dense node array, remap child references, and keep sibling pairs
// consecutive. RootIdx() reports the packed root, or -1 for an empty tree.
template <typename T>
concept SomePool =
    requires(T& pool, const T& source, NodeIdx parent, NodeIdx node_idx) {
      requires SomePackedPool<typename T::PackedPool>;
      { pool.AllocNode(parent) } -> std::same_as<NodeIdx>;
      { pool.AllocChildren(parent) } -> std::same_as<NodeIdx>;
      { pool[node_idx] } -> std::same_as<Node&>;
      { source.Pack() } -> std::same_as<typename T::PackedPool>;
      { std::move(pool).Pack() } -> std::same_as<typename T::PackedPool>;
    };

}  // namespace rtrt::bvh
