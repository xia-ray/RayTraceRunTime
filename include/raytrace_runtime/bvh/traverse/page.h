#pragma once

#include <cstdint>
#include <span>

#include <sycl/queue.hpp>
#include <sycl/sycl.hpp>
#include <sycl/usm.hpp>

#include "raytrace_runtime/bvh/node.h"

namespace rtrt::bvh {

struct PTE {
  NodeIdx node_st = 0, node_ed = 0;
};
inline bool Contains(const PTE& pte, NodeIdx node_idx) {
  return pte.node_st <= node_idx && node_idx < pte.node_ed;
}
using PageTable = sycl::buffer<PTE>;

using PageIdx = std::uint32_t;

class Page {
 public:
  Page(std::int32_t node_capacity, sycl::queue& queue) :
      queue_(queue), capacity_(node_capacity) {
    data_ = sycl::malloc_device<Node>(node_capacity, queue);
    if (!data_) throw std::bad_alloc{};
  }
  Page(const Page&) = delete;
  Page(Page&& rhs) :
      queue_(rhs.queue_), capacity_(rhs.capacity_), data_(rhs.data_) {
    rhs.capacity_ = 0;
    rhs.data_ = nullptr;
  }
  Page& operator=(const Page&) = delete;
  Page& operator=(Page&&) = delete;
  ~Page() {
    if (data_) sycl::free(data_, queue_);
  }

  void Load(std::span<const Node> data, std::size_t offset = 0) {
    assert(offset <= static_cast<std::size_t>(capacity_)
           && data.size() <= capacity_ - offset);
    queue_.copy(data.data(), data_ + offset, data.size()).wait_and_throw();
  }

  const Node* data() const {
    return data_;
  }

 private:
  sycl::queue& queue_;
  std::int32_t capacity_;
  Node* data_;
};

} // namespace rtrt::bvh
