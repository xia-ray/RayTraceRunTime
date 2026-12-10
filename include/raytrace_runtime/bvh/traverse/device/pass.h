#pragma once

#include <algorithm>
#include <limits>
#include <optional>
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
          std::span<const ResidentRange> ranges,
          PerfCounter& stats,
          const trace::Procedure<Logger>& outer_proc) {
  auto proc = outer_proc.Step("device_pass");
  constexpr bool PerfCounters = trace::EnablePerfCnt<Logger>;
  auto& state = context.state;
  const auto count = active.size();
  const auto depth = static_cast<std::size_t>(context.bvh.MaxDepth());
  if (depth > std::numeric_limits<std::size_t>::max() / count)
    throw std::length_error("Traversal stack size overflow");

  // The traversal kernel can exceed the CUDA register budget with the
  // runtime-selected work-group size.
  const auto group_size = std::min<std::size_t>(
      128,
      context.queue.get_device()
          .template get_info<sycl::info::device::max_work_group_size>());
  const auto global_size = (1 + (count - 1) / group_size) * group_size;
  const sycl::nd_range<1> work_range{ sycl::range<1>{ global_size },
                                      sycl::range<1>{ group_size } };

  context.pass_output.emplace(
      PassOutput{ sycl::buffer<bool>(state.cand_data.get_range()),
                  sycl::buffer<CandSlot, 2>(sycl::range<2>{ count, depth }),
                  sycl::buffer<CandIdx>(sycl::range<1>{ count }),
                  sycl::buffer<RayIntersection>(sycl::range<1>{ count }) });
  auto& result = *context.pass_output;
  std::vector<const Node*> pointers;
  for (const auto& page : state.pages) pointers.push_back(page.data());
  const auto range_count = ranges.size();
  sycl::buffer<ResidentRange> lookup(ranges.begin(), ranges.end());
  sycl::buffer<const Node*> pages(pointers.begin(), pointers.end());
  sycl::buffer<std::size_t> jobs(active.begin(), active.end());
  std::optional<sycl::buffer<LookupCounters>> counters;
  if constexpr (PerfCounters) counters.emplace(sycl::range<1>{ 1 });
  auto vertices = context.scene.vertices;
  auto indices = context.scene.indices;
  context.queue
      .submit([&](sycl::handler& handler) {
        sycl::accessor vertices_acc{ vertices, handler, sycl::read_only };
        sycl::accessor indices_acc{ indices, handler, sycl::read_only };
        sycl::accessor rays{ context.rays, handler, sycl::read_only };
        sycl::accessor closest{ context.closest, handler, sycl::read_only };
        sycl::accessor page_table{ state.page_table, handler, sycl::read_only };
        sycl::accessor lookup_acc{ lookup, handler, sycl::read_only };
        sycl::accessor resident{ pages, handler, sycl::read_only };
        sycl::accessor work{ jobs, handler, sycl::read_only };
        sycl::accessor stacks{ state.cand_stacks, handler, sycl::read_only };
        sycl::accessor input{ state.cand_data, handler, sycl::read_only };
        sycl::accessor visited{ result.cand_visited,
                                handler,
                                sycl::read_write };
        sycl::accessor added{ result.new_cand_data, handler, sycl::read_write };
        sycl::accessor tops{ result.new_cand_top,
                                handler,
                                sycl::write_only };
        sycl::accessor hits{ result.hits, handler, sycl::write_only };
        const auto trace_stack = [=](sycl::id<1> tid, LookupCounters* lookups) {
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
          CandPoolState pool;
          const auto ray = rays[stack.ray_idx];
          auto hit = closest[stack.ray_idx];
          const bool valid = ValidRay(ray);
          for (std::size_t i = 0; i < input_count; ++i) marks[i] = !valid;
          const PageTableView table{
            { lookup_acc.template get_multi_ptr<undecorated>().get(),
             range_count },
            lookups
          };
          NewCands next{
            { scratch, depth },
            pool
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
                  resident[slot][candidate.node_idx - page_table[slot].node_st];
              const auto near = RayAABBIntersect(ray, { node.lb, node.ub });
              if (!sycl::isfinite(near) || near > hit.distance) continue;
              if (node.tri_cnt > 0) {
                for (std::int32_t i = 0; i < node.tri_cnt; ++i)
                  IntersectTriangle(
                      ray, node.tri_st + i, vertices_acc, indices_acc, hit);
              } else {
                if (next.Available() < 2) {
                  next.Push(candidate);
                  break;
                }
                next.Push({ node.child_st + 1, near });
                next.Push({ node.child_st, near });
              }
            }
          }
          tops[tid] = pool.top;
          hits[tid] = hit;
        };
        if constexpr (PerfCounters) {
          auto sum = sycl::reduction(
              *counters,
              handler,
              LookupCounters{},
              [](LookupCounters a, LookupCounters b) {
                return LookupCounters{ a.hits + b.hits, a.misses + b.misses };
              },
              sycl::property::reduction::initialize_to_identity{});
          handler.parallel_for(
              work_range, sum, [=](sycl::nd_item<1> item, auto& total) {
                const auto tid = item.get_global_id();
                LookupCounters local;
                if (tid[0] < count) trace_stack(tid, &local);
                total.combine(local);
              });
        } else {
          handler.parallel_for(work_range, [=](sycl::nd_item<1> item) {
            const auto tid = item.get_global_id();
            if (tid[0] < count) trace_stack(tid, nullptr);
          });
        }
      })
      .wait_and_throw();
  if constexpr (PerfCounters) {
    const auto lookups = counters->get_host_access(sycl::read_only)[0];
    stats.hits = lookups.hits;
    stats.misses = lookups.misses;
  }
}

} // namespace rtrt::bvh::traverse::device
