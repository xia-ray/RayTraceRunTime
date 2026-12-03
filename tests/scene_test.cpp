#include <array>
#include <stdexcept>

#include "raytrace_runtime/bvh/construction/algorithm/binned_sah.h"
#include "raytrace_runtime/bvh/pool/linear.h"
#include "raytrace_runtime/bvh/pool/tree.h"
#include "raytrace_runtime/bvh/traverse/mem_scheduler/greedy.h"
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

int main() {
  using namespace rtrt;
  CheckPacking(bvh::DFSPool<>{}, { 0, 1, 2, 5, 6, 7, 8, 3, 4 });
  CheckPacking(bvh::BFSPool<>{}, { 0, 1, 2, 5, 6, 3, 4, 7, 8 });
  Scene scene;
  std::vector<Ray> rays;
  // Reverse spatial order to exercise in-place partitioning.
  for (int i = 9; i >= 0; --i) {
    const float x = 3.f * i;
    const int first = scene.vertices.size();
    scene.vertices.insert(scene.vertices.end(),
                          {
                              {     x, 0, 0 },
                              { x + 1, 0, 0 },
                              {     x, 1, 0 }
    });
    scene.indices.emplace_back(first, first + 1, first + 2);
    rays.push_back({
        { x + .25f, .25f,  1 },
        {        0,    0, -1 }
    });
  }
  // A farther triangle on the same ray must not displace the nearer one.
  scene.vertices.insert(scene.vertices.end(),
                        {
                            { 0, 0, -1 },
                            { 1, 0, -1 },
                            { 0, 1, -1 }
  });
  scene.indices.emplace_back(30, 31, 32);
  rays.push_back({
      { -10, 0,  1 },
      {   0, 0, -1 }
  });
  sycl::queue queue;
  constexpr bvh::traverse::Config config{ sizeof(bvh::Node) };
  const auto check_trace = [&](auto pool) {
    using Pool = decltype(pool);
    auto input = scene;
    bvh::BVH tree(input, bvh::BinnedSAH<8>, std::move(pool));
    if (tree.RootIdx() != 0)
      throw std::runtime_error("Expected the packed root at index zero");
    bvh::traverse::GreedyScheduler<config> scheduler(tree);
    auto hits =
        bvh::traverse::Traverse<config>(rays, input, tree, queue, scheduler);
    for (int i = 0; i < 10; ++i)
      if (hits[i].tri_idx < 0 || input.indices.at(hits[i].tri_idx).x() != 3 * i
          || hits[i].distance != 1)
        throw std::runtime_error("Wrong paged hit");
    if (hits.back().distance != std::numeric_limits<float>::infinity()
        || hits.back().tri_idx != -1)
      throw std::runtime_error("Expected miss");
    Scene empty;
    bvh::BVH empty_tree(empty, bvh::BinnedSAH<8>, Pool{});
    if (empty_tree.NodeCnt() != 0 || empty_tree.RootIdx() != -1)
      throw std::runtime_error("Expected an empty packed tree");
  };
  check_trace(bvh::LinearPool<>{});
  check_trace(bvh::DFSPool<>{});
  check_trace(bvh::BFSPool<>{});
}
