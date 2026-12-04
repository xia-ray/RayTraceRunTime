#pragma once

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "compact.h"
#include "config.h"
#include "device/pass.h"
#include "device/policy/fifo.h"
#include "scheduler/some_scheduler.h"

namespace rtrt::bvh::traverse {

struct Dispatch {
  std::vector<PTE> pages;
  std::vector<std::size_t> active;
};

template <SomePool Pool>
Dispatch PrepareDispatch(State<Pool>& state) {
  auto& plan = *state.plan;
  if (plan.page_swaps.size() != state.pages.size()
      || plan.active.size() != state.cand_stacks.size())
    throw std::logic_error(
        "Schedule returned the wrong number of swaps or flags");

  const auto old = state.page_table.get_host_access(sycl::read_only);
  Dispatch dispatch{
    { old.begin(), old.end() },
    {}
  };
  std::vector<PTE> resident;
  for (std::size_t slot = 0; slot < dispatch.pages.size(); ++slot) {
    if (const auto swap = plan.page_swaps[slot]) {
      if (swap->node_st < 0 || swap->node_ed <= swap->node_st
          || swap->node_ed > state.bvh.NodeCnt()
          || swap->node_ed - swap->node_st > state.page_capacity)
        throw std::logic_error(
            "Scheduled range is outside the packed pool or slot capacity");
      dispatch.pages[slot] = *swap;
    }
    const auto pte = dispatch.pages[slot];
    if (pte.node_st != pte.node_ed) resident.push_back(pte);
  }
  // Merge overlapping ranges only for validation; device slots stay unchanged.
  std::ranges::sort(resident, {}, &PTE::node_st);
  std::size_t merged = 0;
  for (const auto range : resident) {
    if (merged && range.node_st <= resident[merged - 1].node_ed)
      resident[merged - 1].node_ed =
          std::max(resident[merged - 1].node_ed, range.node_ed);
    else resident[merged++] = range;
  }
  resident.resize(merged);
  const auto active = plan.active.get_host_access(sycl::read_only);
  const auto stacks = state.cand_stacks.get_host_access(sycl::read_only);
  const auto data = state.cand_data.get_host_access(sycl::read_only);
  for (std::size_t i = 0; i < active.size(); ++i) {
    if (!active[i]) continue;
    const auto node = data[stacks[i].top].node_idx;
    const auto end =
        std::ranges::upper_bound(resident, node, {}, &PTE::node_st);
    if (end == resident.begin() || !Contains(*(end - 1), node))
      throw std::logic_error(
          "Schedule activated a stack without its top node resident");
    dispatch.active.push_back(i);
  }
  if (dispatch.active.empty())
    throw std::logic_error("Schedule did not activate any work");
  return dispatch;
}

template <SomePool Pool>
std::size_t LoadPages(State<Pool>& state, const Dispatch& dispatch) {
  auto table = state.page_table.get_host_access(sycl::read_write);
  std::size_t loaded = 0;
  for (std::size_t slot = 0; slot < dispatch.pages.size(); ++slot) {
    const auto page = dispatch.pages[slot];
    if (page.node_st == table[slot].node_st
        && page.node_ed == table[slot].node_ed)
      continue;
    state.pages[slot].Load(state.bvh.NodeRange(page.node_st, page.node_ed));
    table[slot] = page;
    ++loaded;
  }
  return loaded;
}

template <Config kConfig,
          Continuation Mode = Continuation::Frontier,
          device::SomePolicy Policy = device::FIFO,
          typename Scheduler,
          SomePool Pool,
          trace::SomeLogger Logger = trace::NullLogger>
requires SomeScheduler<Scheduler, Pool>
std::vector<RayIntersection> Traverse(std::span<const Ray> rays,
                                      const Scene& scene,
                                      const BVH<Pool>& bvh,
                                      sycl::queue& queue,
                                      Scheduler&& scheduler = {},
                                      Logger&& logger = {}) {
  trace::Procedure procedure{ "bvh.traverse", logger };
  if (rays.empty()) return {};
  if (rays.size() > std::numeric_limits<CandIdx>::max())
    throw std::length_error("Too many rays");
  if (!bvh.NodeCnt()) return std::vector<RayIntersection>(rays.size());

  const auto capacity = PageCapacity(kConfig, bvh.NodeCnt());
  const auto page_count = 1 + (bvh.NodeCnt() - 1) / capacity;
  const auto slot_count = kConfig.max_page_count == -1 ?
                              page_count :
                              std::min(bvh.NodeCnt(), kConfig.max_page_count);
  Context<Pool> context{
    .scene = scene,
    .rays = sycl::buffer<Ray>(rays.begin(), rays.end()),
    .closest = sycl::buffer<RayIntersection>(sycl::range<1>{ rays.size() }),
    .state = {
      .bvh = bvh,
      .cand_data = sycl::buffer<Candidate>(sycl::range<1>{ rays.size() }),
      .cand_stacks = sycl::buffer<CandStack>(sycl::range<1>{ rays.size() }),
      .pages = {},
      .page_table = PageTable(sycl::range<1>{ static_cast<std::size_t>(slot_count) }),
      .plan = {},
      .page_capacity = capacity,
      .ray_count = rays.size(),
    },
    .pass_output = {},
    .queue = queue,
  };
  auto& state = context.state;
  state.pages.reserve(slot_count);
  for (NodeIdx slot = 0; slot < slot_count; ++slot)
    state.pages.emplace_back(capacity, queue);
  {
    auto table = state.page_table.get_host_access(sycl::write_only);
    std::fill(table.begin(), table.end(), PTE{});
    auto hits = context.closest.get_host_access(sycl::write_only);
    auto candidates = state.cand_data.get_host_access(sycl::write_only);
    auto stacks = state.cand_stacks.get_host_access(sycl::write_only);
    for (std::size_t i = 0; i < rays.size(); ++i) {
      const auto index = static_cast<CandIdx>(i);
      candidates[i] = { bvh.RootIdx(), 0 };
      stacks[i] = { index, index, index };
      hits[i] = RayIntersection{};
    }
  }

  procedure.Log("rays={} nodes={} page_capacity_nodes={} max_resident_pages={}",
                rays.size(),
                bvh.NodeCnt(),
                capacity,
                slot_count);
  while (true) {
    auto pass = procedure.Step("pass");
    const auto dispatch = [&] {
      auto step = pass.Step("schedule");
      state.plan.emplace(scheduler.Schedule(state));
      return PrepareDispatch(state);
    }();
    const auto loaded = [&] {
      auto step = pass.Step("load_pages");
      return LoadPages(state, dispatch);
    }();
    device::Pass<Policy>(context, dispatch.active, pass);
    const auto pending = [&] {
      auto step = pass.Step("compact");
      return Compact<Mode>(context, dispatch.active);
    }();
    context.pass_output.reset();
    state.plan.reset();
    pass.Log("loaded={} active={} pending={}",
             loaded,
             dispatch.active.size(),
             pending);
    if (!pending) break;
  }
  const auto hits = context.closest.get_host_access(sycl::read_only);
  return { hits.begin(), hits.end() };
}

}  // namespace rtrt::bvh::traverse
