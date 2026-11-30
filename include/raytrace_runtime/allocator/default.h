#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <sycl/sycl.hpp>

namespace rtrt {

class DeviceAllocator {
 public:
  // Allocate on the first device in the context, matching Scene's queue.
  explicit DeviceAllocator(const sycl::context& context) :
      context_(context), device_(context_.get_devices().front()) {
    if (!device_.has(sycl::aspect::usm_device_allocations))
      throw std::invalid_argument(
          "Context's first device does not support device USM");
  }
  template <typename T>
  T* Alloc(std::int64_t count) {
    if (count < 0
        || static_cast<std::uint64_t>(count)
               > std::numeric_limits<size_t>::max() / sizeof(T))
      throw std::invalid_argument("Invalid device allocation count");
    if (count == 0) return nullptr;
    return sycl::malloc_device<T>(
        static_cast<size_t>(count), device_, context_);
  }
  template <typename T>
  void Free(void* ptr) {
    sycl::free(ptr, context_);
  }

 private:
  sycl::context context_;
  sycl::device device_;
};

} // namespace rtrt
