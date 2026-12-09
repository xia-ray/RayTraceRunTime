#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <vector>

#include <sycl/sycl.hpp>

#include "raytrace_runtime/ray.h"

namespace rtrt {

class Camera {
 public:
  Camera(sycl::float3 eye,
         sycl::float3 target,
         float vertical_fov_deg,
         sycl::float3 up = sycl::float3(0, 1, 0)) :
      eye_(eye),
      forward_(Unit(target - eye)),
      right_(Unit(sycl::cross(forward_, up))),
      up_(sycl::cross(right_, forward_)) {
    if (!(vertical_fov_deg > 0 && vertical_fov_deg < 180))
      throw std::invalid_argument(
          "Camera field of view must be between 0 and 180 degrees");
    half_height_ =
        std::tan(vertical_fov_deg * (std::numbers::pi_v<float> / 360.0f));
  }

  // Generate one normalized ray per pixel, in top-to-bottom image order.
  std::vector<Ray> GenerateRays(std::size_t width, std::size_t height) const {
    return GenerateRays(width, height, [] { return std::array{ 0.5f, 0.5f }; });
  }

  template <typename SamplePixel>
  std::vector<Ray> GenerateRays(std::size_t width,
                                std::size_t height,
                                SamplePixel sample_pixel) const {
    if (!width || !height)
      throw std::invalid_argument("Camera image dimensions must be nonzero");
    std::vector<Ray> rays;
    if (width > rays.max_size() / height)
      throw std::length_error("Camera image dimensions are too large");
    rays.reserve(width * height);
    const float half_width =
        half_height_ * (static_cast<float>(width) / height);
    for (std::size_t y = 0; y < height; ++y) {
      for (std::size_t x = 0; x < width; ++x) {
        const auto [dx, dy] = sample_pixel();
        const float u = (2.0f * (x + dx) / width - 1.0f) * half_width;
        const float v = (1.0f - 2.0f * (y + dy) / height) * half_height_;
        rays.push_back(
            { eye_, sycl::normalize(forward_ + u * right_ + v * up_) });
      }
    }
    return rays;
  }

 private:
  static sycl::float3 Unit(sycl::float3 direction) {
    const float length = sycl::length(direction);
    if (!(length > 0) || !std::isfinite(length))
      throw std::invalid_argument(
          "Camera needs a finite view direction and a nonparallel up vector");
    return direction / length;
  }

  sycl::float3 eye_, forward_, right_, up_;
  float half_height_;
};

} // namespace rtrt
