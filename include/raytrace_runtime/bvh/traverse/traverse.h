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

inline Dispatch PrepareDispatch(State& state, Plan& plan) {
  if (plan.page_swaps.size() != state.pages.size()
      || plan.active.size() != state.cand_stacks.size())
    throw std::logic_error(
        "Schedule returned the wrong number of swaps or flags");

  const auto old = state.page_table.get_host_access(sycl::read_only);
  Dispatch dispatch{
    { old.begin(), old.end() },
    {}
  };
  std::vector<bool> resident(state.page_ranges.size());
  for (std::size_t slot = 0; slot < dispatch.pages.size(); ++slot) {
    if (const auto swap = plan.page_swaps[slot]) {
      const auto found = std::find_if(
          state.page_ranges.begin(), state.page_ranges.end(), [&](auto page) {
            return page.data() == swap->data() && page.size() == swap->size();
          });
      if (found == state.page_ranges.end())
        throw std::logic_error("Schedule returned an unknown page");
      const auto first = static_cast<NodeIdx>(found - state.page_ranges.begin())
                       * state.page_capacity;
      dispatch.pages[slot] = { first,
                               first + static_cast<NodeIdx>(swap->size()) };
    }
    const auto pte = dispatch.pages[slot];
    if (pte.node_st == pte.node_ed) continue;
    const auto page = pte.node_st / state.page_capacity;
    if (resident[page])
      throw std::logic_error("Schedule made a page resident more than once");
    resident[page] = true;
  }
  const auto active = plan.active.get_host_access(sycl::read_only);
  const auto stacks = state.cand_stacks.get_host_access(sycl::read_only);
  const auto data = state.cand_data.get_host_access(sycl::read_only);
  for (std::size_t i = 0; i < active.size(); ++i) {
    if (!active[i]) continue;
    if (!resident[data[stacks[i].top].node_idx / state.page_capacity])
      throw std::logic_error("Schedule activated a stack without its top page");
    dispatch.active.push_back(i);
  }
  if (dispatch.active.empty())
    throw std::logic_error("Schedule did not activate any work");
  return dispatch;
}

inline std::size_t LoadPages(State& state, const Dispatch& dispatch) {
  auto table = state.page_table.get_host_access(sycl::read_write);
  std::size_t loaded = 0;
  for (std::size_t slot = 0; slot < dispatch.pages.size(); ++slot) {
    const auto page = dispatch.pages[slot];
    if (page.node_st == table[slot].node_st
        && page.node_ed == table[slot].node_ed)
      continue;
    state.pages[slot].Load(
        state.page_ranges[page.node_st / state.page_capacity]);
    table[slot] = page;
    ++loaded;
  }
  return loaded;
}

template <Config kConfig,
          Continuation Mode = Continuation::Frontier,
          device::SomePolicy Policy = device::FIFO,
          SomeScheduler Scheduler,
          SomePool Pool,
          trace::SomeLogger Logger = trace::NullLogger>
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
                              std::min(page_count, kConfig.max_page_count);
  std::vector<std::span<const Node>> page_ranges;
  page_ranges.reserve(page_count);
  for (NodeIdx i = 0; i < page_count; ++i) {
    const auto first = i * capacity;
    page_ranges.push_back(bvh.NodeRange(
        first, first + std::min(capacity, bvh.NodeCnt() - first)));
  }
  Context<Pool> context{
    scene,
    bvh,
    sycl::buffer<Ray>(rays.begin(), rays.end()),
    sycl::buffer<RayIntersection>(sycl::range<1>{ rays.size() }
    ),
    { sycl::buffer<Candidate>(sycl::range<1>{ rays.size() }),
                                                 sycl::buffer<CandStack>(sycl::range<1>{ rays.size() }),
                                                 {},
                                                 PageTable(sycl::range<1>{ static_cast<std::size_t>(slot_count) }),
                                                 page_ranges, capacity,
                                                 rays.size() },
    {},
    {},
    queue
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
      context.plan.emplace(scheduler.Schedule(state));
      return PrepareDispatch(state, *context.plan);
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
    context.plan.reset();
    pass.Log("loaded={} active={} pending={}",
             loaded,
             dispatch.active.size(),
             pending);
    if (!pending) break;
  }
  const auto hits = context.closest.get_host_access(sycl::read_only);
  return { hits.begin(), hits.end() };
}

} // namespace rtrt::bvh::traverse
