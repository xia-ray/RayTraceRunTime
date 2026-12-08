#pragma once

#include "some_policy.h"

namespace rtrt::bvh::traverse::device {

// Visit the next stack entry only if its page is resident.
class FIFOPolicy {
 public:
  FIFOPolicy(InputCands input, NewCands added, PageTableView pages) :
      input_(input),
      added_(added),
      pages_(pages),
      remaining_(static_cast<CandIdx>(input.candidates_.size())) {
  }

  std::optional<Visit> Next() {
    if (added_.count) {
      const auto slot = Find(pages_, added_.Top().node_idx);
      if (!slot) return {};
      return Visit{ added_.Pop(), *slot };
    }
    if (!remaining_) return {};
    const auto slot = Find(pages_, input_[remaining_ - 1].node_idx);
    if (!slot) return {};
    return Visit{ input_.Visit(--remaining_), *slot };
  }

 private:
  InputCands input_;
  NewCands added_;
  PageTableView pages_;
  CandIdx remaining_;
};

static_assert(SomePolicy<FIFOPolicy>);

} // namespace rtrt::bvh::traverse::device
