#pragma once

#include "some_policy.h"

namespace rtrt::bvh::traverse::device {

class FullPolicy {
 public:
  FullPolicy(InputCands input, NewCands added, PageTableView pages) :
      input_(input), added_(added), pages_(pages) {
  }

  // Check newly generated candidates first, then the incoming stack.
  std::optional<Visit> Next() {
    auto prev = kNoCandSlot;
    for (auto index = added_.state.top; index != kNoCandSlot;) {
      const auto& candidate = added_.data[index];
      if (const auto slot = Find(pages_, candidate.Get().node_idx))
        return Visit{ added_.Remove(index, prev), *slot };
      prev = index;
      index = candidate.next;
    }

    // A selected input branch may need a slot to save itself for the next pass.
    if (!added_.Available()) return {};
    for (auto i = input_.candidates_.size(); i > 0; --i) {
      const auto index = static_cast<CandIdx>(i - 1);
      if (input_.visited_[index]) continue;
      const auto candidate = input_[index];
      const auto slot = Find(pages_, candidate.node_idx);
      if (!slot) continue;
      return Visit{ input_.Visit(index), *slot };
    }
    return {};
  }

 private:
  InputCands input_;
  NewCands added_;
  PageTableView pages_;
};

static_assert(SomePolicy<FullPolicy>);

}  // namespace rtrt::bvh::traverse::device
