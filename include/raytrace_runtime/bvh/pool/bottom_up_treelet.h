#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "treelet.h"

namespace rtrt::bvh {

// Aila and Karras (HPG 2010, section 4.1), with node-only footprints and
// sibling pairs as indivisible units.
template <typename HostAlloc = std::allocator<Node>>
class BottomUpTreeletPool : private LinearPool<HostAlloc> {
 public:
  using PackedPool = TreeletPackedPool<HostAlloc>;
  using LinearPool<HostAlloc>::AllocChildren;
  using LinearPool<HostAlloc>::AllocNode;
  using LinearPool<HostAlloc>::operator[];

  explicit BottomUpTreeletPool(NodeIdx max_nodes = 256, HostAlloc alloc = {}) :
      LinearPool<HostAlloc>(alloc), alloc_(alloc), max_nodes_(max_nodes) {
    if (max_nodes < 2)
      throw std::invalid_argument("A treelet must fit a sibling pair");
  }

  PackedPool Pack() const& {
    return PackTreelets(LinearPool<HostAlloc>::Pack());
  }
  PackedPool Pack() && {
    return PackTreelets(
        std::move(static_cast<LinearPool<HostAlloc>&>(*this)).Pack());
  }

 private:
  template <typename T>
  using RebindAlloc =
      typename std::allocator_traits<HostAlloc>::template rebind_alloc<T>;

  struct Group {
    NodeIdx parent = -1;
    NodeIdx subtree_size = 0;
    NodeIdx best_size = 0;
    double area = 0;
    double cost = 0;
    std::size_t selected_in = 0;
  };

  static double Area(const Node& node) {
    const auto area = AABB::SurfaceArea({ node.lb, node.ub });
    return std::isfinite(area) ? area : 0;
  }

  PackedPool PackTreelets(const ContinuousPackedPool<HostAlloc>& source) const {
    std::vector<Node, HostAlloc> packed(alloc_);
    const RebindAlloc<NodeIdx> index_alloc(alloc_);
    typename PackedPool::Boundaries boundaries({ 0 }, index_alloc);
    const auto count = source.NodeCnt();
    if (!count) return PackedPool(std::move(packed), -1, std::move(boundaries));
    const auto root = source.RootIdx();
    const auto nodes = source.Range(0, count);
    packed.reserve(count);

    // Collapse siblings into an indivisible group. Only the root is alone.
    std::vector<Group, RebindAlloc<Group>> groups(count,
                                                  RebindAlloc<Group>(alloc_));
    for (NodeIdx i = 0; i < count; ++i)
      if (nodes[i].tri_cnt < 0) groups[nodes[i].child_st].parent = i;
    const auto group_size = [root](NodeIdx seed) -> NodeIdx {
      return seed == root ? 1 : 2;
    };
    const auto capacity = std::min(max_nodes_, count);
    const auto penalty = Area(nodes[root]) * capacity / (10.0 * count);

    // The growth score is area / min(subtree_size, remaining). Its maximum
    // comes from either the largest area or the largest area / subtree_size.
    std::vector<NodeIdx, RebindAlloc<NodeIdx>> by_area(index_alloc);
    std::vector<NodeIdx, RebindAlloc<NodeIdx>> by_density(index_alloc);
    std::size_t growth = 0;
    const auto density = [&](NodeIdx seed) {
      return groups[seed].area / groups[seed].subtree_size;
    };
    const auto area_order = [&](NodeIdx a, NodeIdx b) {
      return groups[a].area == groups[b].area ? a > b :
                                                groups[a].area < groups[b].area;
    };
    const auto density_order = [&](NodeIdx a, NodeIdx b) {
      return density(a) == density(b) ? a > b : density(a) < density(b);
    };
    const auto add_children = [&](NodeIdx seed) {
      double cost = 0;
      for (NodeIdx i = seed; i < seed + group_size(seed); ++i) {
        if (nodes[i].tri_cnt >= 0) continue;
        const auto child = nodes[i].child_st;
        by_area.push_back(child);
        std::push_heap(by_area.begin(), by_area.end(), area_order);
        by_density.push_back(child);
        std::push_heap(by_density.begin(), by_density.end(), density_order);
        cost += groups[child].cost;
      }
      return cost;
    };
    const auto start = [&](NodeIdx seed) {
      by_area.clear();
      by_density.clear();
      ++growth;
      return add_children(seed);
    };
    const auto take = [&](NodeIdx remaining) -> NodeIdx {
      const auto discard_selected = [&](auto& heap, const auto& less) {
        while (!heap.empty() && groups[heap.front()].selected_in == growth) {
          std::pop_heap(heap.begin(), heap.end(), less);
          heap.pop_back();
        }
      };
      discard_selected(by_area, area_order);
      if (by_area.empty()) return -1;
      discard_selected(by_density, density_order);
      const auto score = [&](NodeIdx seed) {
        return groups[seed].area
             / std::min(groups[seed].subtree_size, remaining);
      };
      const auto a = by_area.front();
      const auto b = by_density.front();
      const auto next = score(a) == score(b) ? std::min(a, b) :
                        score(a) > score(b)  ? a :
                                               b;
      groups[next].selected_in = growth;
      return next;
    };

    // Forward construction gives children larger indices than their parents.
    // Score each prefix of the greedy growth against solved cut subtrees.
    for (NodeIdx i = count; i-- > 0;) {
      auto& group = groups[i];
      if (i != root && group.parent < 0) continue;
      const auto size = group_size(i);
      group.area = penalty;
      group.subtree_size = size;
      for (NodeIdx node = i; node < i + size; ++node) {
        group.area += Area(nodes[node]);
        if (nodes[node].tri_cnt < 0)
          group.subtree_size += groups[nodes[node].child_st].subtree_size;
      }
      auto cut_cost = start(i);
      group.best_size = size;
      group.cost = group.area + cut_cost;
      for (auto used = size; used <= capacity - 2;) {
        const auto next = take(capacity - used);
        if (next < 0) break;
        cut_cost += add_children(next) - groups[next].cost;
        used += 2;
        const auto cost = group.area + cut_cost;
        if (cost <= group.cost) {
          group.cost = cost;
          group.best_size = used;
        }
      }
    }

    // Replay the chosen prefixes, appending siblings together and remapping
    // only child indices. Cut groups become roots of subsequent ranges.
    std::vector<NodeIdx, RebindAlloc<NodeIdx>> remaining({ root }, index_alloc);
    std::vector<NodeIdx, RebindAlloc<NodeIdx>> relocated(
        count, -1, index_alloc);
    const auto append = [&](NodeIdx seed) {
      const auto parent = groups[seed].parent;
      if (parent >= 0)
        packed[relocated[parent]].child_st =
            static_cast<NodeIdx>(packed.size());
      for (NodeIdx i = seed; i < seed + group_size(seed); ++i) {
        relocated[i] = static_cast<NodeIdx>(packed.size());
        packed.push_back(nodes[i]);
      }
    };
    for (std::size_t i = 0; i < remaining.size(); ++i) {
      const auto seed = remaining[i];
      append(seed);
      start(seed);
      for (auto used = group_size(seed); used < groups[seed].best_size;
           used += 2) {
        const auto next = take(capacity - used);
        assert(next >= 0);
        append(next);
        add_children(next);
      }
      for (const auto next : by_area)
        if (groups[next].selected_in != growth) remaining.push_back(next);
      boundaries.push_back(static_cast<NodeIdx>(packed.size()));
    }
    assert(packed.size() == nodes.size());
    return PackedPool(std::move(packed), 0, std::move(boundaries));
  }

  HostAlloc alloc_;
  NodeIdx max_nodes_;
};

static_assert(SomePool<BottomUpTreeletPool<>>);

}  // namespace rtrt::bvh
