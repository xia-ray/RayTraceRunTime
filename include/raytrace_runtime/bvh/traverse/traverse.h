#pragma once

#include <algorithm>
#include <chrono>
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
  std::vector<device::ResidentRange> resident;
  std::vector<std::size_t> active;
};

inline Dispatch PrepareDispatch(State& state, NodeIdx node_count) {
  auto& plan = *state.plan;
  if (plan.page_swaps.size() != state.pages.size()
      || plan.active.size() != state.cand_stacks.size())
    throw std::logic_error(
        "Schedule returned the wrong number of swaps or flags");

  const auto old = state.page_table.get_host_access(sycl::read_only);
  Dispatch dispatch{
    { old.begin(), old.end() },
    {},
    {}
  };
  auto& resident = dispatch.resident;
  for (PageIdx slot = 0; slot < dispatch.pages.size(); ++slot) {
    if (const auto swap = plan.page_swaps[slot]) {
      if (swap->node_st < 0 || swap->node_ed <= swap->node_st
          || swap->node_ed > node_count
          || swap->node_ed - swap->node_st > state.page_capacity)
        throw std::logic_error(
            "Scheduled range is outside the packed pool or slot capacity");
      dispatch.pages[slot] = *swap;
    }
    const auto pte = dispatch.pages[slot];
    if (pte.node_st != pte.node_ed) resident.push_back({ pte, slot });
  }
  std::ranges::sort(
      resident, {}, [](const auto& entry) { return entry.range.node_st; });
  // Keep only the uncovered part of each range. The original slot bounds
  // still determine the offset when reading a node.
  std::size_t count = 0;
  for (auto entry : resident) {
    if (count)
      entry.range.node_st =
          std::max(entry.range.node_st, resident[count - 1].range.node_ed);
    if (entry.range.node_st < entry.range.node_ed) resident[count++] = entry;
  }
  resident.resize(count);
  const device::PageTableView lookup{
    { resident.data(), resident.size() }
  };
  const auto active = plan.active.get_host_access(sycl::read_only);
  const auto stacks = state.cand_stacks.get_host_access(sycl::read_only);
  const auto data = state.cand_data.get_host_access(sycl::read_only);
  for (std::size_t i = 0; i < active.size(); ++i) {
    if (!active[i]) continue;
    const auto node = data[stacks[i].top].node_idx;
    if (!device::Find(lookup, node))
      throw std::logic_error(
          "Schedule activated a stack without its top node resident");
    dispatch.active.push_back(i);
  }
  if (dispatch.active.empty())
    throw std::logic_error("Schedule did not activate any work");
  return dispatch;
}

template <SomePool Pool>
void LoadPages(Context<Pool>& context, const Dispatch& dispatch) {
  auto& state = context.state;
  auto table = state.page_table.get_host_access(sycl::read_write);
  for (std::size_t slot = 0; slot < dispatch.pages.size(); ++slot) {
    const auto page = dispatch.pages[slot];
    if (page.node_st == table[slot].node_st
        && page.node_ed == table[slot].node_ed)
      continue;
    state.pages[slot].Load(context.bvh.NodeRange(page.node_st, page.node_ed));
    table[slot] = page;
  }
}

template <Config kConfig,
          Continuation Mode = Continuation::Frontier,
          device::SomePolicy Policy = device::FIFOPolicy,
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
  constexpr bool collect_counters = trace::EnablePerfCnt<Logger>;
  using Clock = std::chrono::steady_clock;
  const auto now = [] {
    if constexpr (collect_counters) return Clock::now();
    else return Clock::time_point{};
  };
  const auto milliseconds = [](Clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
  };
  const auto traversal_start = now();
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
    .bvh = bvh,
    .rays = sycl::buffer<Ray>(rays.begin(), rays.end()),
    .closest = sycl::buffer<RayIntersection>(sycl::range<1>{ rays.size() }),
    .state = {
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
    const auto pass_start = now();
    auto pass = procedure.Step("pass");
    PerfCounter stats;
    const auto schedule_start = now();
    const auto dispatch = [&] {
      auto step = pass.Step("schedule");
      state.plan.emplace(scheduler.Schedule(state, context.bvh));
      return PrepareDispatch(state, context.bvh.NodeCnt());
    }();
    const auto scheduled = now();
    {
      auto step = pass.Step("load_pages");
      LoadPages(context, dispatch);
    }
    const auto pages_loaded = now();
    // The packet describes exactly the work and residency of this dispatch.
    pass.LogTraverse(state);
    if constexpr (collect_counters) {
      stats.candidate_stacks = state.cand_stacks.size();
      stats.active_stacks = dispatch.active.size();
      stats.total_rays = state.ray_count;
    }
    const auto device_start = now();
    device::Pass<Policy>(context, dispatch.active, dispatch.resident, stats, pass);
    const auto traced = now();
    const auto pending = [&] {
      auto step = pass.Step("compact");
      return Compact<Mode>(context, dispatch.active,
                           collect_counters ? &stats : nullptr);
    }();
    const auto compacted = now();
    context.pass_output.reset();
    state.plan.reset();
    if constexpr (collect_counters) {
      const auto pass_end = now();
      stats.elapsed_ms = milliseconds(pass_end - traversal_start);
      stats.pass_ms = milliseconds(pass_end - pass_start);
      stats.schedule_ms = milliseconds(scheduled - schedule_start);
      stats.load_pages_ms = milliseconds(pages_loaded - scheduled);
      stats.device_pass_ms = milliseconds(traced - device_start);
      stats.compact_ms = milliseconds(compacted - traced);
      pass.LogPerfCounters(stats);
    }
    if (!pending) break;
  }
  const auto hits = context.closest.get_host_access(sycl::read_only);
  return { hits.begin(), hits.end() };
}

}  // namespace rtrt::bvh::traverse
