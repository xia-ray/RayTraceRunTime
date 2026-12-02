#pragma once

#include <concepts>
#include <cstdint>
#include <span>

#include <raytrace_runtime/bvh/node.h>

namespace rtrt::bvh {

template <typename T>
concept SomePool = requires(T pool,
                            NodeIdx parent,
                            NodeIdx node_idx,
                            const T cpool,
                            NodeIdx node_st,
                            NodeIdx node_ed) {
  { pool.AllocNode(parent) } -> std::same_as<NodeIdx>;
  { pool.AllocChildren(parent) } -> std::same_as<NodeIdx>;
  { cpool.NodeCnt() } -> std::same_as<std::int32_t>;
  { pool[node_idx] } -> std::same_as<Node&>;
  { cpool.Range(node_st, node_ed) } -> std::same_as<std::span<const Node>>;
};

}  // namespace rtrt::bvh