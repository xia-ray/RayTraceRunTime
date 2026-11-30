#include "raytrace_runtime/scene.h"

#include <atomic>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {
void Check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

bool Near(float a, float b) {
  return std::abs(a - b) < 1.0e-5f;
}

void CheckMiss(const rtrt::RayIntersection& hit) {
  Check(hit.distance == -1.0f && hit.tri_idx == -1, "Incorrect miss sentinel");
  Check(sycl::length(hit.hit_pos) == 0.0f && sycl::length(hit.normal) == 0.0f,
        "Miss fields must be initialized");
}

struct AllocationStats {
  size_t live_bytes = 0, allocations = 0, deallocations = 0;
  unsigned types = 0;
  int successful_allocations_before_failure = -1;
  std::unordered_map<void*, size_t> sizes;
};

struct TrackingAllocator {
  rtrt::DeviceAllocator base;
  sycl::context context;
  std::shared_ptr<AllocationStats> stats;

  TrackingAllocator(const sycl::context& ctx,
                    std::shared_ptr<AllocationStats> state) :
      base(ctx), context(ctx), stats(state) {
  }

  template <typename T>
  T* Alloc(int64_t count) {
    if (stats->successful_allocations_before_failure == 0) return nullptr;
    if (stats->successful_allocations_before_failure > 0)
      --stats->successful_allocations_before_failure;
    auto* pointer = base.Alloc<T>(count);
    if (!pointer) return nullptr;
    Check(sycl::get_pointer_type(pointer, context) == sycl::usm::alloc::device,
          "BVH allocation is not device USM in the supplied context");
    Check(sycl::get_pointer_device(pointer, context)
              == context.get_devices().front(),
          "BVH allocation uses the wrong device");
    stats->sizes.emplace(pointer, count * sizeof(T));
    stats->live_bytes += count * sizeof(T);
    ++stats->allocations;
    stats->types |= std::is_same_v<T, int32_t> ? 1 : 2;
    return pointer;
  }

  template <typename T>
  void Free(void* pointer) {
    base.Free<T>(pointer);
    stats->live_bytes -= stats->sizes.at(pointer);
    stats->sizes.erase(pointer);
    ++stats->deallocations;
  }
};

struct HostAllocationStats {
  std::atomic<size_t> live_bytes{ 0 }, allocations{ 0 }, deallocations{ 0 };
  std::atomic<unsigned> types{ 0 };
};

template <typename T>
struct TrackingHostAllocator {
  using value_type = T;
  std::shared_ptr<HostAllocationStats> stats;

  TrackingHostAllocator() = delete;
  explicit TrackingHostAllocator(std::shared_ptr<HostAllocationStats> state) :
      stats(state) {
  }

  template <typename U>
  TrackingHostAllocator(const TrackingHostAllocator<U>& other) :
      stats(other.stats) {
  }

  T* allocate(size_t count) {
    auto* pointer = std::allocator<T>{}.allocate(count);
    stats->live_bytes += count * sizeof(T);
    ++stats->allocations;
    constexpr unsigned type = std::is_same_v<T, float>                 ? 1 :
                              std::is_same_v<T, int32_t>               ? 2 :
                              std::is_same_v<T, rtrt::Ray>             ? 4 :
                              std::is_same_v<T, rtrt::RayIntersection> ? 8 :
                                                                         16;
    stats->types.fetch_or(type);
    return pointer;
  }

  void deallocate(T* pointer, size_t count) {
    std::allocator<T>{}.deallocate(pointer, count);
    stats->live_bytes -= count * sizeof(T);
    ++stats->deallocations;
  }

  template <typename U>
  bool operator==(const TrackingHostAllocator<U>& other) const {
    return stats == other.stats;
  }
};

void HostAndDeviceTracking(const sycl::context& context) {
  auto device_stats = std::make_shared<AllocationStats>();
  auto host_stats = std::make_shared<HostAllocationStats>();
  using HostAllocator = TrackingHostAllocator<std::byte>;
  using Scene = rtrt::Scene<TrackingAllocator, HostAllocator>;
  std::optional<Scene::Buffer<rtrt::RayIntersection>> result;
  {
    std::vector<float> vertices = { -1, -1, 0, 1, -1, 0, 0, 1, 0 };
    std::vector<int32_t> indices = { 0, 1, 2 };
    std::vector<rtrt::Ray> rays = {
      { { 0, 0, 1 }, { 0, 0, -1 } }
    };
    rtrt::Scene scene{ context,
                       sycl::span<float>(vertices),
                       sycl::span<int32_t>(indices),
                       TrackingAllocator(context, device_stats),
                       HostAllocator(host_stats) };
    static_assert(std::is_same_v<decltype(scene), Scene>);
    const size_t geometry_bytes =
        vertices.size() * sizeof(float) + indices.size() * sizeof(int32_t);
    Check(host_stats->live_bytes == geometry_bytes,
          "Geometry host allocations not tracked");
    const size_t before_build = host_stats->allocations;
    scene.BuildBVH();
    Check(
        host_stats->allocations > before_build && (host_stats->types & 16) != 0,
        "BVH host scratch allocations not tracked");
    Check(host_stats->live_bytes == geometry_bytes,
          "BVH host scratch allocations leaked");
    const size_t device_bytes = device_stats->live_bytes;
    Check(device_bytes > 0, "BVH device allocations not tracked");
    scene.BuildBVH();
    Check(host_stats->live_bytes == geometry_bytes
              && device_stats->live_bytes == device_bytes,
          "Rebuild leaked host or device storage");
    auto moved = std::move(scene);
    for (int pass = 0; pass < 2; ++pass) {
      result.emplace(moved.Trace(sycl::span<rtrt::Ray>(rays)));
      Check(result->get_allocator().stats == host_stats,
            "Result did not retain host allocator");
      auto hits = result->get_host_access(sycl::read_only);
      Check(hits[0].tri_idx == 0 && Near(hits[0].distance, 1),
            "Dual allocator trace incorrect");
    }
    // The output may map device storage without a host allocation callback.
    Check((host_stats->types & 7) == 7,
          "Geometry or ray host allocations not tracked");
  }
  Check(device_stats->live_bytes == 0 && device_stats->sizes.empty(),
        "Device storage leaked");
  Check(host_stats->live_bytes <= sizeof(rtrt::RayIntersection),
        "Scene host storage leaked");
  {
    auto hits = result->get_host_access(sycl::read_only);
    Check(hits[0].tri_idx == 0, "Result invalid after Scene destruction");
  }
  result.reset();
  Check(host_stats->live_bytes == 0
            && host_stats->allocations == host_stats->deallocations,
        "Host allocations/deallocations unbalanced");
  Check(device_stats->allocations == device_stats->deallocations,
        "Device allocations/deallocations unbalanced");
}

void AllocatorTracking(const sycl::context& context) {
  auto stats = std::make_shared<AllocationStats>();
  using Allocator = TrackingAllocator;
  using Scene = rtrt::Scene<Allocator>;
  std::optional<Scene::Buffer<rtrt::RayIntersection>> retained_result;
  {
    std::vector<float> vertices = { -1, -1, 0, 1, -1, 0, 0, 1, 0 };
    std::vector<int32_t> indices = { 0, 1, 2 };
    std::vector<rtrt::Ray> rays = {
      { { 0, 0, 1 }, { 0, 0, -1 } }
    };
    rtrt::Scene scene{ context,
                       sycl::span<float>(vertices),
                       sycl::span<int32_t>(indices),
                       Allocator(context, stats) };
    static_assert(std::is_same_v<decltype(scene), Scene>);
    static_assert(!std::is_copy_constructible_v<Scene>);
    Check(stats->live_bytes == 0, "BVH allocated before BuildBVH");
    scene.BuildBVH();
    Check(
        stats->live_bytes > 0 && stats->sizes.size() == 2 && stats->types == 3,
        "BVH nodes and triangle order were not tracked");
    // Rebuilding must release the old BVH allocations.
    const size_t after_build = stats->live_bytes;
    scene.BuildBVH();
    Check(stats->live_bytes == after_build,
          "Rebuilding leaked tracked allocations");
    // Fail the second allocation: the partial replacement must be freed and
    // the old BVH must remain valid for subsequent traces.
    stats->successful_allocations_before_failure = 1;
    bool failed = false;
    try {
      scene.BuildBVH();
    } catch (const std::bad_alloc&) { failed = true; }
    Check(
        failed && stats->live_bytes == after_build && stats->sizes.size() == 2,
        "Failed rebuild leaked storage or discarded the previous BVH");
    stats->successful_allocations_before_failure = -1;
    auto moved = std::move(scene);
    for (int pass = 0; pass < 2; ++pass) {
      retained_result.emplace(moved.Trace(sycl::span<rtrt::Ray>(rays)));
      auto hits = retained_result->get_host_access(sycl::read_only);
      Check(hits[0].tri_idx == 0 && Near(hits[0].distance, 1),
            "Custom allocator changed tracing");
    }
    Check(stats->live_bytes == after_build, "Trace changed BVH storage usage");
  }
  Check(stats->live_bytes == 0 && stats->sizes.empty(),
        "BVH allocations were not freed");
  {
    auto hits = retained_result->get_host_access(sycl::read_only);
    Check(hits[0].tri_idx == 0, "Result did not survive Scene destruction");
  }
  retained_result.reset();
  Check(stats->live_bytes == 0, "Tracked storage leaked");
  Check(stats->allocations == stats->deallocations,
        "Allocation/deallocation counts differ");
}

void BasicHits(const sycl::context& context) {
  // Far triangle first: the returned index must refer to the original order.
  std::vector<float> vertices = { -1, -1, -2, 1, -1, -2, 0, 1, -2,
                                  -1, -1, 0,  1, -1, 0,  0, 1, 0 };
  std::vector<int32_t> indices = { 0, 1, 2, 3, 4, 5 };
  rtrt::Scene scene{ context,
                     sycl::span<float>(vertices),
                     sycl::span<int32_t>(indices) };
  // Scene owns a copy; changing and releasing the source must be safe.
  vertices.assign(1000, 99.0f);
  indices.clear();
  indices.shrink_to_fit();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::vector<rtrt::Ray> rays = {
    {   { 0, 0, 2 }, { 0, 0, -1 } }, // nearest
    {   { 0, 0, 2 }, { 0, 0, -2 } }, // non-unit direction
    {  { 0, 0, -1 },  { 0, 0, 1 } }, // back face
    {   { 0, 0, 0 }, { 0, 0, -1 } }, // on surface
    {   { 0, 0, 2 },  { 0, 0, 1 } }, // away
    {   { 3, 0, 2 }, { 0, 0, -1 } }, // parallel to and outside x slab
    {   { 0, 0, 2 },  { 1, 0, 0 } }, // parallel to triangle
    {   { 0, 0, 2 },  { 0, 0, 0 } }, // invalid
    { { nan, 0, 2 }, { 0, 0, -1 } },
    { { -1, -1, 2 }, { 0, 0, -1 } }
  };  // exactly on box boundary/vertex
  for (int pass = 0; pass < 2; ++pass) {
    if (pass) scene.BuildBVH();
    auto result = scene.Trace(sycl::span<rtrt::Ray>(rays));
    auto hits = result.get_host_access(sycl::read_only);
    for (size_t i :
         { size_t{ 0 }, size_t{ 1 }, size_t{ 2 }, size_t{ 3 }, size_t{ 9 } }) {
      Check(hits[i].tri_idx == 1, "Nearest triangle index incorrect");
      Check(Near(hits[i].hit_pos.z(), 0.0f), "Hit position incorrect");
      Check(Near(hits[i].normal.z(), 1.0f), "Geometric normal incorrect");
    }
    Check(Near(hits[0].distance, 2) && Near(hits[1].distance, 1)
              && Near(hits[2].distance, 1) && Near(hits[3].distance, 0),
          "Ray parameter incorrect");
    for (size_t i = 4; i < 9; ++i) CheckMiss(hits[i]);
  }
}

void GridTraversal(const sycl::context& context) {
  std::vector<float> vertices;
  std::vector<int32_t> indices;
  std::vector<rtrt::Ray> rays;
  // Separated triangles with varying heights, inserted in reverse spatial
  // order.
  for (int y = 7; y >= 0; --y) {
    for (int x = 7; x >= 0; --x) {
      const auto base = static_cast<int32_t>(vertices.size() / 3);
      const float px = 3.0f * x, py = 3.0f * y,
                  z = static_cast<float>((x + y) % 3);
      vertices.insert(vertices.end(),
                      { px, py, z, px + 1, py, z, px, py + 1, z });
      indices.insert(indices.end(), { base, base + 1, base + 2 });
      rays.push_back({
          { px + 0.2f, py + 0.2f,  5 },
          {         0,         0, -1 }
      });
    }
  }
  // Degenerate triangle must never produce a hit.
  indices.insert(indices.end(), { 0, 0, 0 });
  rtrt::Scene scene{ context,
                     sycl::span<float>(vertices),
                     sycl::span<int32_t>(indices) };
  scene.BuildBVH();
  auto result = scene.Trace(sycl::span<rtrt::Ray>(rays));
  auto hits = result.get_host_access(sycl::read_only);
  for (size_t i = 0; i < rays.size(); ++i) {
    Check(hits[i].tri_idx == static_cast<int32_t>(i),
          "BVH traversal lost original triangle ID");
    Check(Near(hits[i].distance, 5.0f - vertices[9 * i + 2]),
          "BVH hit distance incorrect");
  }
}

void EmptyAndInvalid(const sycl::context& context) {
  std::vector<float> vertices;
  std::vector<int32_t> indices;
  rtrt::Scene empty{ context,
                     sycl::span<float>(vertices),
                     sycl::span<int32_t>(indices) };
  std::vector<rtrt::Ray> rays = {
    { { 0, 0, 1 }, { 0, 0, -1 } }
  };
  auto result = empty.Trace(sycl::span<rtrt::Ray>(rays));
  {
    auto hits = result.get_host_access(sycl::read_only);
    CheckMiss(hits[0]);
  }
  rays.clear();
  Check(empty.Trace(sycl::span<rtrt::Ray>(rays)).size() == 0,
        "Empty ray result size incorrect");
  auto rejected = [&] {
    try {
      rtrt::Scene invalid{ context,
                           sycl::span<float>(vertices),
                           sycl::span<int32_t>(indices) };
    } catch (const std::invalid_argument&) { return true; }
    return false;
  };
  vertices = { 0, 0 };
  Check(rejected(), "Malformed positions accepted");
  vertices = { 0, 0, 0 };
  indices = { 0, 0 };
  Check(rejected(), "Malformed indices accepted");
  indices = { 0, 0, 1 };
  Check(rejected(), "Out-of-range index accepted");
  indices = { 0, 0, -1 };
  Check(rejected(), "Negative index accepted");
  indices = { 0, 0, 0 };
  vertices[0] = std::numeric_limits<float>::infinity();
  Check(rejected(), "Nonfinite position accepted");
}
}  // namespace

int main() {
  try {
    const sycl::context context{ sycl::device{ sycl::default_selector_v } };
    BasicHits(context);
    GridTraversal(context);
    EmptyAndInvalid(context);
    AllocatorTracking(context);
    HostAndDeviceTracking(context);
    std::cout << "Scene checks passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
