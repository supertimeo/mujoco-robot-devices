// Images RGBA 8 bits, ligne 0 en haut, et échantillonnage bilinéaire
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>

#include <immintrin.h>

namespace robot_devices {

struct ConstImage {
  const uint8_t* data;
  int width, height;
  const uint8_t* Row(int y) const { return data + static_cast<size_t>(y) * width * 4; }
};

struct Image {
  uint8_t* data;
  int width, height;
  uint8_t* Row(int y) const { return data + static_cast<size_t>(y) * width * 4; }
  operator ConstImage() const { return {data, width, height}; }
};

// Couleur (0 à 255, 4 canaux) à la position (x, y), centres de pixels aux coordonnées entières, bords prolongés
inline __m128 Sample(const ConstImage& image, float x, float y) {
  x = std::clamp(x, 0.0f, static_cast<float>(image.width - 1));
  y = std::clamp(y, 0.0f, static_cast<float>(image.height - 1));
  const int ix = std::min(static_cast<int>(x), std::max(image.width - 2, 0));
  const int iy = std::min(static_cast<int>(y), std::max(image.height - 2, 0));
  const float fx = x - ix, fy = y - iy;
  const uint8_t* top = image.Row(iy) + 4 * ix;
  const uint8_t* bottom = image.height > 1 ? top + 4 * static_cast<size_t>(image.width) : top;
  const auto pixel = [](const uint8_t* p) {
    int value;
    std::memcpy(&value, p, 4);
    return _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(value)));
  };
  const int next = image.width > 1 ? 4 : 0;
  const __m128 wx = _mm_set1_ps(fx);
  const __m128 a = pixel(top), b = pixel(bottom);
  const __m128 high = _mm_fmadd_ps(_mm_sub_ps(pixel(top + next), a), wx, a);
  const __m128 low = _mm_fmadd_ps(_mm_sub_ps(pixel(bottom + next), b), wx, b);
  return _mm_fmadd_ps(_mm_sub_ps(low, high), _mm_set1_ps(fy), high);
}

inline void Store(uint8_t* out, __m128 color) {
  const __m128i words = _mm_packs_epi32(_mm_cvtps_epi32(color), _mm_setzero_si128());
  const int value = _mm_cvtsi128_si32(_mm_packus_epi16(words, words));
  std::memcpy(out, &value, 4);
}

}  // namespace robot_devices
