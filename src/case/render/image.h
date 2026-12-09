#pragma once

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>

#include <sycl/sycl.hpp>

namespace rtrt::cases {

inline void WritePpm(const std::filesystem::path& path,
                     std::span<const sycl::float3> pixels,
                     std::size_t width,
                     std::size_t height) {
  std::ofstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("Cannot open output image");
  file << "P6\n" << width << ' ' << height << "\n255\n";
  for (const auto& pixel : pixels) {
    for (int channel = 0; channel < 3; ++channel) {
      const float linear = std::clamp(pixel[channel], 0.0f, 1.0f);
      const float srgb = linear <= 0.0031308f ?
                             12.92f * linear :
                             1.055f * std::pow(linear, 1.0f / 2.4f) - 0.055f;
      file.put(static_cast<char>(
          static_cast<unsigned char>(std::lround(255 * srgb))));
    }
  }
  file.close();
  if (!file) throw std::runtime_error("Cannot write output image");
}

} // namespace rtrt::cases
