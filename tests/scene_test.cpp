#include <stdexcept>

#include "raytrace_runtime/bvh/construction/algorithm/binned_sah.h"
#include "raytrace_runtime/bvh/pool/linear.h"
#include "raytrace_runtime/bvh/traverse/mem_scheduler/greedy.h"
#include "raytrace_runtime/bvh/traverse/traverse.h"

int main() {
  using namespace rtrt;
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
  for (auto order : { bvh::ConstructOrder::DFSForward,
                      bvh::ConstructOrder::DFSBackward,
                      bvh::ConstructOrder::BFS }) {
    bvh::BVH tree(scene, bvh::BinnedSAH<8>, bvh::LinearPool<>{}, order);
    bvh::traverse::GreedyScheduler<config> scheduler(tree);
    auto hits =
        bvh::traverse::Traverse<config>(rays, scene, tree, queue, scheduler);
    for (int i = 0; i < 10; ++i)
      if (hits[i].tri_idx < 0 || scene.indices.at(hits[i].tri_idx).x() != 3 * i
          || hits[i].distance != 1)
        throw std::runtime_error("Wrong paged hit");
    if (hits.back().distance != std::numeric_limits<float>::infinity()
        || hits.back().tri_idx != -1)
      throw std::runtime_error("Expected miss");
  }
}
