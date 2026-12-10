#pragma once

#include <cassert>
#include <cstdint>
#include <limits>

#include <sycl/sycl_span.hpp>

#include "../state.h"

namespace rtrt::bvh::traverse::device {

struct ResidentRange {
  PTE range;
  PageIdx slot;
};

struct LookupCounters {
  std::uint64_t hits = 0, misses = 0;
};

struct PageTableView {
  // Sorted, disjoint ranges that map back to the physical page slots.
  sycl::span<const ResidentRange> ranges;
  LookupCounters* counters = nullptr;
};

struct InputCands {
  sycl::span<const Candidate> candidates_;
  sycl::span<bool> visited_;

  Candidate Visit(CandIdx index) {
    const auto candidate = (*this)[index];
    visited_[index] = true;
    return candidate;
  }

  Candidate operator[](CandIdx index) const {
    assert(index < candidates_.size() && !visited_[index]);
    return candidates_[index];
  }
};

inline constexpr auto kNoCandSlot = std::numeric_limits<CandIdx>::max();

struct CandSlot {
  union {
    NodeIdx node_idx;
    CandIdx next_free;
  };
  // Live slots have a nonnegative distance and link to the next candidate.
  float t_near;
  CandIdx next;

  Candidate Get() const {
    assert(t_near >= 0);
    return { node_idx, t_near };
  }
};

struct CandPoolState {
  CandIdx top = kNoCandSlot;
  CandIdx free = kNoCandSlot;
  CandIdx end = 0; // Slots beyond this index have never been used.
  CandIdx count = 0;
};

struct NewCands {
  sycl::span<CandSlot> data;
  CandPoolState& state;

  std::size_t Available() const {
    return data.size() - state.count;
  }

  void Push(Candidate candidate) {
    assert(Available() && candidate.t_near >= 0);
    CandIdx index;
    if (state.free != kNoCandSlot) {
      index = state.free;
      assert(data[index].t_near < 0);
      state.free = data[index].next_free;
    } else index = state.end++;
    data[index] = { .node_idx = candidate.node_idx,
                    .t_near = candidate.t_near,
                    .next = state.top };
    state.top = index;
    ++state.count;
  }
  Candidate Remove(CandIdx index, CandIdx prev) {
    auto& slot = data[index];
    const auto candidate = slot.Get();
    if (prev == kNoCandSlot) state.top = slot.next;
    else data[prev].next = slot.next;
    slot.next_free = state.free;
    slot.t_near = -1;
    state.free = index;
    --state.count;
    return candidate;
  }
  Candidate Pop() {
    assert(state.top != kNoCandSlot);
    return Remove(state.top, kNoCandSlot);
  }
  Candidate Top() const {
    assert(state.top != kNoCandSlot);
    return data[state.top].Get();
  }
};

} // namespace rtrt::bvh::traverse::device
