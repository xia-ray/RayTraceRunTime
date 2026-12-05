#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <deque>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "linear.h"
#include "raytrace_runtime/bvh/construction/aabb.h"

namespace rtrt::bvh {

template <typename HostAlloc = std::allocator<Node>>
class TreeletPackedPool : public ContinuousPackedPool<HostAlloc> {
  using IndexAlloc =
      typename std::allocator_traits<HostAlloc>::template rebind_alloc<NodeIdx>;

 public:
  using Boundaries = std::vector<NodeIdx, IndexAlloc>;

  TreeletPackedPool(std::vector<Node, HostAlloc> nodes,
                    NodeIdx root,
                    Boundaries boundaries) :
      ContinuousPackedPool<HostAlloc>(std::move(nodes), root),
      boundaries_(std::move(boundaries)) {
  }

  // Treelet i occupies [boundaries[i], boundaries[i + 1]).
  std::span<const NodeIdx> TreeletBoundaries() const {
    return boundaries_;
  }

 private:
  Boundaries boundaries_;
};

template <typename HostAlloc = std::allocator<Node>>
class TreeletPool {
 public:
  using PackedPool = TreeletPackedPool<HostAlloc>;

  explicit TreeletPool(NodeIdx max_nodes = 256, HostAlloc alloc = {}) :
      source_(alloc), alloc_(alloc), max_nodes_(max_nodes) {
    if (max_nodes < 2)
      throw std::invalid_argument("A treelet must fit a sibling pair");
  }

  NodeIdx AllocNode(NodeIdx parent) {
    return source_.AllocNode(parent);
  }
  NodeIdx AllocChildren(NodeIdx parent) {
    return source_.AllocChildren(parent);
  }
  Node& operator[](NodeIdx node) {
    return source_[node];
  }
  PackedPool Pack() const& {
    return PackTreelets(source_.Pack());
  }
  PackedPool Pack() && {
    return PackTreelets(std::move(source_).Pack());
  }

 private:
  template <typename T>
  using RebindAlloc =
      typename std::allocator_traits<HostAlloc>::template rebind_alloc<T>;

  struct Pair {
    NodeIdx first;
    NodeIdx parent;
    double score;
  };

  PackedPool PackTreelets(const ContinuousPackedPool<HostAlloc>& source) const {
    std::vector<Node, HostAlloc> packed(alloc_);
    const RebindAlloc<NodeIdx> index_alloc(alloc_);
    typename PackedPool::Boundaries boundaries({ 0 }, index_alloc);
    const auto count = source.NodeCnt();
    if (!count) return PackedPool(std::move(packed), -1, std::move(boundaries));
    const auto nodes = source.Range(0, count);
    packed.reserve(count);

    // The forward builder always allocates a child pair after its parent.
    std::vector<NodeIdx, RebindAlloc<NodeIdx>> subtree(count, 1, index_alloc);
    for (NodeIdx i = count; i > 0; --i) {
      const auto& node = nodes[i - 1];
      if (node.tri_cnt < 0)
        subtree[i - 1] += subtree[node.child_st] + subtree[node.child_st + 1];
    }

    const RebindAlloc<Pair> pair_alloc(alloc_);
    std::deque<Pair, RebindAlloc<Pair>> remaining(pair_alloc);
    std::vector<Pair, RebindAlloc<Pair>> cut(pair_alloc);
    const auto less = [](const Pair& a, const Pair& b) {
      return a.score == b.score ? a.first > b.first : a.score < b.score;
    };
    const auto append = [&](NodeIdx old) {
      const auto here = static_cast<NodeIdx>(packed.size());
      const auto& node = nodes[old];
      packed.push_back(node);
      if (node.tri_cnt >= 0) return;
      const auto first = node.child_st;
      const auto area = [](const Node& child) {
        return AABB::SurfaceArea({ child.lb, child.ub });
      };
      const double gain =
          static_cast<double>(area(nodes[first])) + area(nodes[first + 1]);
      const auto footprint =
          std::min(max_nodes_, subtree[first] + subtree[first + 1]);
      cut.push_back({ first, here, std::isnan(gain) ? 0.0 : gain / footprint });
      std::push_heap(cut.begin(), cut.end(), less);
    };
    const auto append_pair = [&](const Pair& pair) {
      packed[pair.parent].child_st = static_cast<NodeIdx>(packed.size());
      append(pair.first);
      append(pair.first + 1);
    };

    append(source.RootIdx());
    for (;;) {
      const auto start = boundaries.back();
      while (!cut.empty()
             && static_cast<NodeIdx>(packed.size()) - start <= max_nodes_ - 2) {
        std::pop_heap(cut.begin(), cut.end(), less);
        const auto pair = cut.back();
        cut.pop_back();
        append_pair(pair);
      }
      boundaries.push_back(static_cast<NodeIdx>(packed.size()));
      // Unexpanded cut edges become the seeds of later treelets.
      remaining.insert(remaining.end(), cut.begin(), cut.end());
      cut.clear();
      if (remaining.empty()) break;
      const auto seed = remaining.front();
      remaining.pop_front();
      append_pair(seed);
    }
    assert(packed.size() == nodes.size());
    return PackedPool(std::move(packed), 0, std::move(boundaries));
  }

  LinearPool<HostAlloc> source_;
  HostAlloc alloc_;
  NodeIdx max_nodes_;
};

static_assert(SomePool<TreeletPool<>>);

} // namespace rtrt::bvh
