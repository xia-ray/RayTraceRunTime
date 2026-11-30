// Usage: simple <scene.gltf|scene.glb> [output.ppm]
// Renders static triangle geometry with an automatically framed camera.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "../load_gltf.h"
#include "raytrace_runtime/scene.h"

namespace {

struct MemoryUsage {
  std::atomic<size_t> current{ 0 }, peak{ 0 };

  void Add(size_t bytes) noexcept {
    const size_t live =
        current.fetch_add(bytes, std::memory_order_relaxed) + bytes;
    size_t previous_peak = peak.load(std::memory_order_relaxed);
    while (previous_peak < live
           && !peak.compare_exchange_weak(
               previous_peak, live, std::memory_order_relaxed)) {}
  }

  void Remove(size_t bytes) noexcept {
    current.fetch_sub(bytes, std::memory_order_relaxed);
  }
};

// Copies and allocator rebinds share counters, including buffers retained by
// SYCL. Atomics allow the runtime to allocate/free host storage on other
// threads.
template <typename T>
struct TrackingHostAllocator {
  using value_type = T;
  std::shared_ptr<MemoryUsage> usage;

  explicit TrackingHostAllocator(std::shared_ptr<MemoryUsage> state) :
      usage(state) {
  }

  template <typename U>
  TrackingHostAllocator(const TrackingHostAllocator<U>& other) :
      usage(other.usage) {
  }

  T* allocate(size_t count) {
    T* pointer = std::allocator<T>{}.allocate(count);
    usage->Add(count * sizeof(T));
    return pointer;
  }

  void deallocate(T* pointer, size_t count) noexcept {
    std::allocator<T>{}.deallocate(pointer, count);
    usage->Remove(count * sizeof(T));
  }

  template <typename U>
  bool operator==(const TrackingHostAllocator<U>& other) const noexcept {
    return usage == other.usage;
  }
};

struct DeviceMemoryUsage : MemoryUsage {
  std::mutex mutex;
  std::unordered_map<void*, size_t> sizes;
};

// Free<T> receives no element count, so remember each allocation's byte size.
class TrackingDeviceAllocator {
 public:
  TrackingDeviceAllocator(const sycl::context& context,
                          std::shared_ptr<DeviceMemoryUsage> usage) :
      base_(context), usage_(usage) {
  }

  template <typename T>
  T* Alloc(int64_t count) {
    T* pointer = base_.Alloc<T>(count);
    if (!pointer) return nullptr;
    const size_t bytes = static_cast<size_t>(count) * sizeof(T);
    try {
      std::lock_guard lock(usage_->mutex);
      usage_->sizes.emplace(pointer, bytes);
      usage_->Add(bytes);
    } catch (...) {
      base_.Free<T>(pointer);
      throw;
    }
    return pointer;
  }

  template <typename T>
  void Free(void* pointer) {
    if (!pointer) return;
    std::lock_guard lock(usage_->mutex);
    const size_t bytes = usage_->sizes.at(pointer);
    base_.Free<T>(pointer);
    usage_->sizes.erase(pointer);
    usage_->Remove(bytes);
  }

 private:
  rtrt::DeviceAllocator base_;
  std::shared_ptr<DeviceMemoryUsage> usage_;
};

void PrintMemory(std::string_view stage,
                 const MemoryUsage& host,
                 const MemoryUsage& device) {
  std::cout << std::format("{}:", stage) << std::endl;
  std::cout << std::format(std::locale(""),
                           "\thost: {:L} Bytes (peak {:L} Bytes)",
                           host.current.load(),
                           host.peak.load())
            << std::endl;
  std::cout << std::format(std::locale(""),
                           "\tdevice: {:L} Bytes (peak {:L} Bytes)",
                           device.current.load(),
                           device.peak.load())
            << std::endl;
}

} // namespace

int main(int argc, char** argv) {
  using namespace rtrt;
  using namespace rtrt::cases;
  if (argc < 2 || argc > 3) {
    std::cerr << "Usage: simple <scene.gltf|scene.glb> [output.ppm]\n";
    return 1;
  }
  try {
    auto geometry = LoadScene(std::filesystem::absolute(argv[1]));
    const sycl::context context{ sycl::device{ sycl::default_selector_v } };
    auto host_usage = std::make_shared<MemoryUsage>();
    auto device_usage = std::make_shared<DeviceMemoryUsage>();
    std::cout << "Tracked Scene allocations in bytes (excludes loader/runtime "
                 "allocations):\n";
    {
      rtrt::Scene scene{ context,
                         sycl::span<float>(geometry.vertices),
                         sycl::span<int32_t>(geometry.indices),
                         TrackingDeviceAllocator(context, device_usage),
                         TrackingHostAllocator<std::byte>(host_usage) };
      PrintMemory("After scene creation", *host_usage, *device_usage);
      scene.BuildBVH();
      PrintMemory("After BVH build", *host_usage, *device_usage);

      const float infinity = std::numeric_limits<float>::infinity();
      sycl::float3 lower(infinity), upper(-infinity);
      for (size_t i = 0; i < geometry.vertices.size(); i += 3) {
        const sycl::float3 p(geometry.vertices[i],
                             geometry.vertices[i + 1],
                             geometry.vertices[i + 2]);
        lower = sycl::fmin(lower, p);
        upper = sycl::fmax(upper, p);
      }
      const auto center = lower * 0.5f + upper * 0.5f;
      const auto extent = upper - lower;
      const float radius = 0.5f * sycl::length(extent);
      if (!std::isfinite(radius) || radius <= 0.0f)
        throw std::runtime_error(
            "Scene bounds must have a finite, nonzero extent");
      constexpr size_t width = 512, height = 512;
      constexpr float tan_half_fov =
          0.41421356f;  // 45 degree vertical field of view.
      const float camera_distance =
          radius * 1.1f * std::sqrt(1.0f + tan_half_fov * tan_half_fov)
          / tan_half_fov;
      const auto eye = center + sycl::float3(0.0f, 0.0f, camera_distance);
      std::vector<rtrt::Ray> rays(width * height);
      for (size_t y = 0; y < height; ++y) {
        for (size_t x = 0; x < width; ++x) {
          const float u = (2.0f * (x + 0.5f) / width - 1.0f) * tan_half_fov;
          const float v = (1.0f - 2.0f * (y + 0.5f) / height) * tan_half_fov;
          rays[y * width + x] = { eye,
                                  sycl::normalize(sycl::float3(u, v, -1.0f)) };
        }
      }
      auto intersections = scene.Trace(sycl::span<rtrt::Ray>(rays));
      auto hits = intersections.get_host_access(sycl::read_only);
      PrintMemory("After tracing", *host_usage, *device_usage);
      const std::filesystem::path output = argc == 3 ? argv[2] : "output.ppm";
      std::ofstream image(output, std::ios::binary);
      if (!image) throw std::runtime_error("Cannot open output image");
      image << "P6\n" << width << ' ' << height << "\n255\n";
      size_t hit_count = 0;
      for (size_t i = 0; i < rays.size(); ++i) {
        unsigned char rgb[3] = { 24, 28, 36 };
        if (hits[i].distance >= 0.0f) {
          ++hit_count;
          // Display geometric normals as RGB; materials and textures are
          // ignored.
          for (int c = 0; c < 3; ++c)
            rgb[c] = static_cast<unsigned char>(
                255.0f
                * std::clamp(hits[i].normal[c] * 0.5f + 0.5f, 0.0f, 1.0f));
        }
        image.write(reinterpret_cast<const char*>(rgb), sizeof(rgb));
      }
      image.close();
      if (!image) throw std::runtime_error("Failed to write output image");
      std::cout << "Loaded " << geometry.vertices.size() / 3 << " vertices, "
                << geometry.indices.size() / 3 << " triangles; " << hit_count
                << " rays hit. Wrote " << output << '\n';
    }
    PrintMemory("After cleanup", *host_usage, *device_usage);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "simple: " << error.what() << '\n';
    return 1;
  }
}
