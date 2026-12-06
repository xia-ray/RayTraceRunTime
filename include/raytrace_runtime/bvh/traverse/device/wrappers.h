#pragma once

#include <cassert>
#include <cstdint>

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

struct NewCands {
  sycl::span<Candidate> data;
  CandIdx& count;

  void Push(Candidate candidate) {
    assert(count < data.size());
    data[count++] = candidate;
  }
  Candidate Pop() {
    const auto candidate = Top();
    --count;
    return candidate;
  }
  Candidate Top() const {
    assert(count > 0);
    return data[count - 1];
  }
};

} // namespace rtrt::bvh::traverse::device
