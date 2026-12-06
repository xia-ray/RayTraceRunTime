#pragma once

#include <concepts>
#include <optional>

#include "../wrappers.h"

namespace rtrt::bvh::traverse::device {

inline std::optional<PageIdx> Find(PageTableView table, NodeIdx node) {
  const auto ranges = table.ranges;
  std::size_t first = 0;
  std::size_t last = ranges.size();
  while (first < last) {
    const auto mid = first + (last - first) / 2;
    if (ranges[mid].range.node_ed <= node) first = mid + 1;
    else last = mid;
  }
  if (first < ranges.size() && Contains(ranges[first].range, node)) {
    if (table.counters) ++table.counters->hits;
    return ranges[first].slot;
  }
  if (table.counters) ++table.counters->misses;
  return {};
}

struct Visit {
  Candidate candidate;
  PageIdx slot;
};

template <typename T>
concept SomePolicy = requires(T& policy) {
  { policy.Next() } -> std::same_as<std::optional<Visit>>;
} && std::constructible_from<T, InputCands, NewCands, PageTableView>;

} // namespace rtrt::bvh::traverse::device
