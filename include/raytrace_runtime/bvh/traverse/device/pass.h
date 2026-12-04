#pragma once

#include <limits>
#include <stdexcept>

#include <sycl/sycl.hpp>

#include "../context.h"
#include "intersect.h"
#include "policy/some_policy.h"
#include "raytrace_runtime/trace/procedure.h"

namespace rtrt::bvh::traverse::device {

template <SomePolicy Policy, SomePool Pool, trace::SomeLogger Logger>
void Pass(Context<Pool>& context,
          std::span<const std::size_t> active,
          const trace::Procedure<Logger>& outer_proc) {
  auto proc = outer_proc.Step("device_pass");
  auto& state = context.state;
  const auto count = active.size();
  const auto depth = static_cast<std::size_t>(context.bvh.MaxDepth());
  if (depth > std::numeric_limits<std::size_t>::max() / count)
    throw std::length_error("Traversal stack size overflow");

  context.pass_output.emplace(
      PassOutput{ sycl::buffer<bool>(state.cand_data.get_range()),
                  sycl::buffer<Candidate, 2>(sycl::range<2>{ count, depth }),
                  sycl::buffer<CandIdx>(sycl::range<1>{ count }),
                  sycl::buffer<RayIntersection>(sycl::range<1>{ count }) });
  auto& result = *context.pass_output;
  std::vector<const Node*> pointers;
  for (const auto& page : state.pages) pointers.push_back(page.data());
  const auto slot_count = pointers.size();
  sycl::buffer<const Node*> pages(pointers.begin(), pointers.end());
  sycl::buffer<std::size_t> jobs(active.begin(), active.end());
  auto vertices = context.scene.vertices;
  auto indices = context.scene.indices;
  context.queue
      .submit([&](sycl::handler& handler) {
        sycl::accessor vertices_acc{ vertices, handler, sycl::read_only };
        sycl::accessor indices_acc{ indices, handler, sycl::read_only };
        sycl::accessor rays{ context.rays, handler, sycl::read_only };
        sycl::accessor closest{ context.closest, handler, sycl::read_only };
        sycl::accessor page_table{ state.page_table, handler, sycl::read_only };
        sycl::accessor resident{ pages, handler, sycl::read_only };
        sycl::accessor work{ jobs, handler, sycl::read_only };
        sycl::accessor stacks{ state.cand_stacks, handler, sycl::read_only };
        sycl::accessor input{ state.cand_data, handler, sycl::read_only };
        sycl::accessor visited{ result.cand_visited,
                                handler,
                                sycl::read_write };
        sycl::accessor added{ result.new_cand_data, handler, sycl::read_write };
        sycl::accessor lengths{ result.new_cand_cnt,
                                handler,
                                sycl::write_only };
        sycl::accessor hits{ result.hits, handler, sycl::write_only };
        handler.parallel_for(sycl::range<1>{ count }, [=](sycl::id<1> tid) {
          constexpr auto undecorated = sycl::access::decorated::no;
          const auto stack = stacks[work[tid]];
          const auto input_count =
              static_cast<std::size_t>(stack.top) - stack.bottom + 1;
          auto* marks = visited.template get_multi_ptr<undecorated>().get()
                      + stack.bottom;
          const auto* data =
              input.template get_multi_ptr<undecorated>().get() + stack.bottom;
          auto* scratch = added.template get_multi_ptr<undecorated>().get()
                        + tid[0] * depth;
          CandIdx size = 0;
          const auto ray = rays[stack.ray_idx];
          auto hit = closest[stack.ray_idx];
          const bool valid = ValidRay(ray);
          for (std::size_t i = 0; i < input_count; ++i) marks[i] = !valid;
          const PageTableView table{
            page_table.template get_multi_ptr<undecorated>().get(), slot_count
          };
          NewCands next{
            { scratch, depth },
            size
          };
          Policy policy(
              {
                  {  data, input_count },
                  { marks, input_count }
          },
              next,
              table);
          if (valid) {
            while (const auto item = policy.Next()) {
              const auto candidate = item->candidate;
              if (candidate.t_near > hit.distance) continue;
              const auto slot = item->slot;
              const auto node =
                  resident[slot][candidate.node_idx - table[slot].node_st];
              const auto near = RayAABBIntersect(ray, { node.lb, node.ub });
              if (!sycl::isfinite(near) || near > hit.distance) continue;
              if (node.tri_cnt > 0) {
                for (std::int32_t i = 0; i < node.tri_cnt; ++i)
                  IntersectTriangle(
                      ray, node.tri_st + i, vertices_acc, indices_acc, hit);
              } else {
                next.Push({ node.child_st + 1, near });
                next.Push({ node.child_st, near });
              }
            }
          }
          lengths[tid] = size;
          hits[tid] = hit;
        });
      })
      .wait_and_throw();
}

} // namespace rtrt::bvh::traverse::device
