#include <array>
#include <iostream>
#include <stdexcept>

#include "raytrace_runtime/bvh/construction/algorithm/binned_sah.h"
#include "raytrace_runtime/bvh/pool/bottom_up_treelet.h"
#include "raytrace_runtime/bvh/pool/linear.h"
#include "raytrace_runtime/bvh/pool/tree.h"
#include "raytrace_runtime/bvh/pool/treelet.h"
#include "raytrace_runtime/bvh/traverse/scheduler/greedy.h"
#include "raytrace_runtime/bvh/traverse/scheduler/treelet.h"
#include "raytrace_runtime/bvh/traverse/traverse.h"

template <rtrt::bvh::SomePool Pool>
void CheckPacking(Pool pool, const std::array<rtrt::bvh::NodeIdx, 9>& order) {
  using rtrt::bvh::NodeIdx;
  const auto root = pool.AllocNode(-1);
  const auto left = pool.AllocChildren(root);
  const auto right = left + 1;
  // Allocate the right branch first so neither packing order is the input
  // order.
  const auto right_child = pool.AllocChildren(right);
  const auto left_child = pool.AllocChildren(left);
  const auto grandchild = pool.AllocChildren(left_child);
  const std::array<NodeIdx, 9> children{ left, left_child, right_child,
                                         -1,   -1,         grandchild,
                                         -1,   -1,         -1 };
  for (NodeIdx i = 0; i < children.size(); ++i) {
    auto& node = pool[i];
    node.lb = sycl::float3(static_cast<float>(i), 0, 0);
    node.tri_cnt = children[i] < 0 ? 1 : -1;
    if (children[i] < 0) node.tri_st = i;
    else node.child_st = children[i];
  }

  const auto packed = pool.Pack();
  if (packed.RootIdx() != 0 || packed.NodeCnt() != order.size())
    throw std::runtime_error("Wrong packed root or node count");
  const auto nodes = packed.Range(0, packed.NodeCnt());
  for (NodeIdx i = 0; i < nodes.size(); ++i) {
    const auto old = order[i];
    const auto& node = nodes[i];
    if (node.lb.x() != old) throw std::runtime_error("Wrong packing order");
    if (children[old] < 0) {
      if (node.tri_cnt != 1 || node.tri_st != old)
        throw std::runtime_error("Packing changed a leaf triangle range");
    } else if (node.tri_cnt != -1 || node.child_st < 0
               || node.child_st >= packed.NodeCnt() - 1
               || order[node.child_st] != children[old]
               || order[node.child_st + 1] != children[old] + 1) {
      throw std::runtime_error("Packing broke a child pair");
    }
  }
}

namespace {

namespace bvh = rtrt::bvh;

void CheckBottomUpTreeletPacking() {
  bvh::BottomUpTreeletPool<> pool(4);
  const auto root = pool.AllocNode(-1);
  const auto children = pool.AllocChildren(root);
  const auto grandchildren = pool.AllocChildren(children);
  const std::array<float, 5> widths{ 12, 10, 1, 9, 9 };
  for (bvh::NodeIdx i = 0; i < widths.size(); ++i) {
    auto& node = pool[i];
    const float start = i == children + 1 ? 11 : 0;
    node.lb = { start, 0, 0 };
    node.ub = { start + widths[i], 1, 0 };
    node.tri_cnt = 1;
    node.tri_st = i;
  }
  pool[root].tri_cnt = -1;
  pool[root].child_st = children;
  pool[children].tri_cnt = -1;
  pool[children].child_st = grandchildren;

  const auto packed = pool.Pack();
  // Growing the root to three nodes would cut the two large grandchildren.
  // Leaving the root alone lets all four descendants share one treelet.
  if (!std::ranges::equal(packed.TreeletBoundaries(), std::array{ 0, 1, 5 }))
    throw std::runtime_error("Bottom-up packing missed the cheaper root cut");
  const auto nodes = packed.Range(0, 5);
  if (packed.RootIdx() != 0 || nodes[0].child_st != 1 ||
      nodes[1].child_st != 3 || nodes[2].tri_st != 2 ||
      nodes[3].tri_st != 3 || nodes[4].tri_st != 4)
    throw std::runtime_error("Bottom-up packing changed BVH connectivity");
}

struct TrackingScheduler {
  bvh::traverse::GreedyScheduler greedy;
  bool batched = false;
  bool deferred = false;

  template <bvh::SomePool Pool>
  bvh::traverse::Plan Schedule(const bvh::traverse::State<Pool>& state) {
    auto plan = greedy.Schedule(state);
    const auto active = plan.active.get_host_access(sycl::read_write);
    if (!deferred) {
      // The first ray hits, so dropping its inactive stack would fail below.
      active[0] = false;
      deferred = true;
    }
    auto stack_buffer = state.cand_stacks;
    auto candidate_buffer = state.cand_data;
    const auto stacks = stack_buffer.get_host_access(sycl::read_only);
    const auto candidates = candidate_buffer.get_host_access(sycl::read_only);
    bvh::NodeIdx first = -1;
    for (std::size_t i = 0; i < active.size(); ++i) {
      if (!active[i]) continue;
      const auto page =
          candidates[stacks[i].top].node_idx / state.page_capacity;
      if (first < 0) first = page;
      else batched |= first != page;
    }
    return plan;
  }
};
struct RangeScheduler {
  bool unaligned = false;

  template <bvh::SomePool Pool>
  bvh::traverse::Plan Schedule(const bvh::traverse::State<Pool>& state) {
    auto stacks_buffer = state.cand_stacks;
    auto data_buffer = state.cand_data;
    const auto stacks = stacks_buffer.get_host_access(sycl::read_only);
    const auto data = data_buffer.get_host_access(sycl::read_only);
    const auto first = data[stacks[0].top].node_idx;
    const bvh::PTE range{ first,
                          first
                              + std::min<bvh::NodeIdx>(
                                  state.page_capacity,
                                  state.bvh.NodeCnt() - first) };
    unaligned |= first % state.page_capacity != 0;
    bvh::traverse::Plan plan{
      { range }, sycl::buffer<bool>(sycl::range<1>{ stacks.size() })
    };
    auto active = plan.active.get_host_access(sycl::write_only);
    for (std::size_t i = 0; i < stacks.size(); ++i)
      active[i] = bvh::Contains(range, data[stacks[i].top].node_idx);
    return plan;
  }
};

}  // namespace

int main() try {
  using namespace rtrt;
  CheckPacking(bvh::DFSPool<>{}, { 0, 1, 2, 5, 6, 7, 8, 3, 4 });
  CheckPacking(bvh::BFSPool<>{}, { 0, 1, 2, 5, 6, 3, 4, 7, 8 });
  CheckBottomUpTreeletPacking();
  std::vector<sycl::float3> vertices;
  std::vector<sycl::int3> indices;
  std::vector<Ray> rays;
  // Reverse spatial order to exercise in-place partitioning.
  for (int i = 9; i >= 0; --i) {
    const float x = 3.f * i;
    const int first = vertices.size();
    vertices.insert(vertices.end(),
                    {
                        {     x, 0, 0 },
                        { x + 1, 0, 0 },
                        {     x, 1, 0 }
    });
    indices.emplace_back(first, first + 1, first + 2);
    rays.push_back({
        { x + .25f, .25f,  1 },
        {        0,    0, -1 }
    });
  }
  // A farther triangle on the same ray must not displace the nearer one.
  vertices.insert(vertices.end(),
                  {
                      { 0, 0, -1 },
                      { 1, 0, -1 },
                      { 0, 1, -1 }
  });
  indices.emplace_back(30, 31, 32);
  rays.push_back({
      { -10, 0,  1 },
      {   0, 0, -1 }
  });
  sycl::queue queue;
  constexpr bvh::traverse::Config one_page{ .page_size = sizeof(bvh::Node),
                                            .max_page_count = 1 };
  constexpr bvh::traverse::Config two_pages{ .page_size = sizeof(bvh::Node),
                                             .max_page_count = 2 };
  const auto check_trace = [&]<bvh::traverse::Config config,
                               bvh::traverse::Continuation policy,
                               typename Scheduler = TrackingScheduler>(
                               auto pool, Scheduler scheduler = {}) {
    using Pool = decltype(pool);
    Scene input{ sycl::buffer<sycl::float3>(vertices.begin(), vertices.end()),
                 sycl::buffer<sycl::int3>(indices.begin(), indices.end()) };
    bvh::BVH tree(input, bvh::BinnedSAH<8>, std::move(pool));
    if (tree.RootIdx() != 0)
      throw std::runtime_error("Expected the packed root at index zero");
    if constexpr (std::same_as<Scheduler, bvh::traverse::TreeletScheduler>) {
      const auto bounds = tree.Packed().TreeletBoundaries();
      if (bounds.size() < 3 || bounds.front() != 0
          || bounds.back() != tree.NodeCnt())
        throw std::runtime_error(
            "Expected multiple treelets covering the tree");
      for (std::size_t i = 1; i < bounds.size(); ++i) {
        if (bounds[i] <= bounds[i - 1] || bounds[i] - bounds[i - 1] > 5)
          throw std::runtime_error("Invalid treelet size");
        for (const auto& node : tree.NodeRange(bounds[i - 1], bounds[i]))
          if (node.tri_cnt < 0
              && std::binary_search(
                  bounds.begin(), bounds.end(), node.child_st + 1))
            throw std::runtime_error("Treelet boundary split a sibling pair");
      }
    }
    auto hits =
        bvh::traverse::Traverse<config, policy, bvh::traverse::device::FIFO>(
            rays, input, tree, queue, scheduler);
    if constexpr (std::same_as<Scheduler, RangeScheduler>) {
      if (!scheduler.unaligned)
        throw std::runtime_error("Expected an unaligned page replacement");
    } else if constexpr (std::same_as<Scheduler, TrackingScheduler>) {
      if (config.max_page_count > 1 && !scheduler.batched)
        throw std::runtime_error("Expected multiple page queues in a pass");
    }
    const auto reordered = input.indices.get_host_access(sycl::read_only);
    for (int i = 0; i < 10; ++i)
      if (hits[i].tri_idx < 0 || reordered[hits[i].tri_idx].x() != 3 * i
          || hits[i].distance != 1)
        throw std::runtime_error("Wrong paged hit");
    if (hits.back().distance != std::numeric_limits<float>::infinity()
        || hits.back().tri_idx != -1)
      throw std::runtime_error("Expected miss");
    Scene empty{ sycl::buffer<sycl::float3>(sycl::range<1>{ 0 }),
                 sycl::buffer<sycl::int3>(sycl::range<1>{ 0 }) };
    bvh::BVH empty_tree(empty, bvh::BinnedSAH<8>, Pool{});
    if (empty_tree.NodeCnt() != 0 || empty_tree.RootIdx() != -1)
      throw std::runtime_error("Expected an empty packed tree");
  };
  using bvh::traverse::Continuation;
  check_trace.operator()<one_page, Continuation::Frontier>(bvh::LinearPool<>{});
  check_trace.operator()<one_page, Continuation::Frontier>(bvh::DFSPool<>{});
  check_trace.operator()<one_page, Continuation::Frontier>(bvh::BFSPool<>{});
  check_trace.operator()<two_pages, Continuation::Stack>(bvh::LinearPool<>{});
  check_trace.operator()<two_pages, Continuation::SplitStack>(
      bvh::LinearPool<>{});
  check_trace.operator()<two_pages, Continuation::Frontier>(
      bvh::LinearPool<>{});
  constexpr bvh::traverse::Config arbitrary_range{ .page_size =
                                                       3 * sizeof(bvh::Node),
                                                   .max_page_count = 1 };
  check_trace.operator()<arbitrary_range, Continuation::Stack>(
      bvh::LinearPool<>{}, RangeScheduler{});
  constexpr bvh::traverse::Config treelet_config{ .page_size =
                                                      5 * sizeof(bvh::Node),
                                                  .max_page_count = 2 };
  check_trace.operator()<treelet_config, Continuation::Stack>(
      bvh::TreeletPool<>{ 5 }, bvh::traverse::TreeletScheduler{});
  check_trace.operator()<treelet_config, Continuation::SplitStack>(
      bvh::BottomUpTreeletPool<>{ 5 }, bvh::traverse::TreeletScheduler{});
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
