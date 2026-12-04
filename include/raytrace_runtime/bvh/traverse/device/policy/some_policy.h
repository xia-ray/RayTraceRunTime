#pragma once

#include <concepts>
#include <optional>

#include "../wrappers.h"

namespace rtrt::bvh::traverse::device {

inline std::optional<PageIdx> Find(PageTableView table, NodeIdx node) {
  for (PageIdx slot = 0; slot < table.size(); ++slot)
    if (Contains(table[slot], node)) return slot;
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
