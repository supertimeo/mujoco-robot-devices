#include "imaging/jpeg.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include <immintrin.h>

namespace robot_devices {
namespace {

// Tables de quantification de l'annexe K de la norme JPEG
constexpr int kLuma[64] = {16, 11, 10, 16, 24,  40,  51,  61,  12, 12, 14, 19, 26,  58,  60,  55,
                           14, 13, 16, 24, 40,  57,  69,  56,  14, 17, 22, 29, 51,  87,  80,  62,
                           18, 22, 37, 56, 68,  109, 103, 77,  24, 35, 55, 64, 81,  104, 113, 92,
                           49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99};
constexpr int kChroma[64] = {17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99,
                             99, 99, 47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
                             99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99};

struct Tables {
  alignas(32) float dct[64], transposed[64], luma[64], chroma[64];

  explicit Tables(int quality) {
    for (int i = 0; i < 8; i++) {
      for (int j = 0; j < 8; j++) {
        const double c = (i ? 0.5 : std::sqrt(0.125)) * std::cos((2 * j + 1) * i * 3.14159265358979 / 16);
        dct[8 * i + j] = transposed[8 * j + i] = static_cast<float>(c);
      }
    }
    // Facteur d'échelle de libjpeg
    const int scale = quality < 50 ? 5000 / quality : 200 - 2 * quality;
    for (int i = 0; i < 64; i++) {
      luma[i] = static_cast<float>(std::clamp((kLuma[i] * scale + 50) / 100, 1, 255));
      chroma[i] = static_cast<float>(std::clamp((kChroma[i] * scale + 50) / 100, 1, 255));
    }
  }
};

// out = a * b, matrices 8x8 ; b et out ont leur propre pas de ligne
void Multiply(const float* a, int a_stride, const float* b, int b_stride, float* out, int out_stride) {
  __m256 rows[8], result[8];
  for (int k = 0; k < 8; k++) rows[k] = _mm256_loadu_ps(b + static_cast<ptrdiff_t>(k) * b_stride);
  for (int i = 0; i < 8; i++) {
    const float* row = a + static_cast<ptrdiff_t>(i) * a_stride;
    __m256 sum = _mm256_mul_ps(_mm256_set1_ps(row[0]), rows[0]);
    for (int k = 1; k < 8; k++) sum = _mm256_fmadd_ps(_mm256_set1_ps(row[k]), rows[k], sum);
    result[i] = sum;
  }
  for (int i = 0; i < 8; i++) _mm256_storeu_ps(out + static_cast<ptrdiff_t>(i) * out_stride, result[i]);
}

void QuantizeBlock(float* block, int stride, const float* steps, const Tables& t) {
  alignas(32) float a[64], b[64];
  Multiply(t.dct, 8, block, stride, a, 8);
  Multiply(a, 8, t.transposed, 8, b, 8);
  for (int i = 0; i < 64; i += 8) {
    const __m256 step = _mm256_load_ps(steps + i);
    const __m256 level = _mm256_round_ps(_mm256_div_ps(_mm256_load_ps(b + i), step),
                                         _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    _mm256_store_ps(b + i, _mm256_mul_ps(level, step));
  }
  Multiply(t.transposed, 8, b, 8, a, 8);
  Multiply(a, 8, t.dct, 8, block, stride);
}

}  // namespace

void JpegPass::Apply(uint8_t* image, int width, int height, int channels, bool bgr, int quality, ThreadPool& pool) {
  const Tables tables(quality);
  const int first = bgr ? 2 : 0;  // position du rouge
  const int stride = (width + 15) / 16 * 16, half = stride / 2, bands = (height + 15) / 16;
  luma_.resize(static_cast<size_t>(stride) * bands * 16);
  blue_.resize(static_cast<size_t>(half) * bands * 8);
  red_.resize(blue_.size());

  // Luminance pleine résolution, couleurs deux fois plus petites, puis quantification
  pool.For(bands, 1, [&](int begin, int end) {
    for (int band = begin; band < end; band++) {
      float* luma = &luma_[static_cast<size_t>(band) * 16 * stride];
      float* blue = &blue_[static_cast<size_t>(band) * 8 * half];
      float* red = &red_[static_cast<size_t>(band) * 8 * half];
      std::fill_n(blue, 8 * static_cast<size_t>(half), 0.0f);
      std::fill_n(red, 8 * static_cast<size_t>(half), 0.0f);
      for (int y = 0; y < 16; y++) {
        const uint8_t* row = image + static_cast<size_t>(std::min(16 * band + y, height - 1)) * width * channels;
        float* line = luma + static_cast<size_t>(y) * stride;
        float *cb = blue + static_cast<size_t>(y / 2) * half, *cr = red + static_cast<size_t>(y / 2) * half;
        for (int x = 0; x < stride; x++) {
          const uint8_t* p = row + static_cast<size_t>(std::min(x, width - 1)) * channels;
          const float r = p[first], g = p[1], b = p[2 - first];
          line[x] = 0.299f * r + 0.587f * g + 0.114f * b - 128;
          cb[x / 2] += 0.25f * (-0.168736f * r - 0.331264f * g + 0.5f * b);
          cr[x / 2] += 0.25f * (0.5f * r - 0.418688f * g - 0.081312f * b);
        }
      }
      for (int x = 0; x < stride; x += 8) {
        QuantizeBlock(luma + x, stride, tables.luma, tables);
        QuantizeBlock(luma + 8 * static_cast<size_t>(stride) + x, stride, tables.luma, tables);
      }
      for (int x = 0; x < half; x += 8) {
        QuantizeBlock(blue + x, half, tables.chroma, tables);
        QuantizeBlock(red + x, half, tables.chroma, tables);
      }
    }
  });

  // Couleurs agrandies par interpolation (3/4, 1/4), comme le font les décodeurs courants
  pool.For(height, 32, [&](int begin, int end) {
    std::vector<float> cb(static_cast<size_t>(half) + 2), cr(cb.size());
    const auto level = [](float v) { return static_cast<uint8_t>(std::clamp(v + 0.5f, 0.0f, 255.0f)); };
    for (int y = begin; y < end; y++) {
      const int near_row = y / 2, far_row = std::clamp(y % 2 ? near_row + 1 : near_row - 1, 0, bands * 8 - 1);
      const auto mix = [&](const std::vector<float>& plane, std::vector<float>& out) {
        const float *a = &plane[static_cast<size_t>(near_row) * half], *b = &plane[static_cast<size_t>(far_row) * half];
        for (int x = 0; x < half; x++) out[x + 1] = 0.75f * a[x] + 0.25f * b[x];
        out[0] = out[1];
        out[half + 1] = out[half];
      };
      mix(blue_, cb);
      mix(red_, cr);
      const float* line = &luma_[static_cast<size_t>(y) * stride];
      uint8_t* row = image + static_cast<size_t>(y) * width * channels;
      for (int x = 0; x < width; x++) {
        const int c = x / 2 + 1, neighbor = x % 2 ? c + 1 : c - 1;
        const float u = 0.75f * cb[c] + 0.25f * cb[neighbor], v = 0.75f * cr[c] + 0.25f * cr[neighbor];
        const float l = line[x] + 128;
        uint8_t* p = row + static_cast<size_t>(x) * channels;
        p[first] = level(l + 1.402f * v);
        p[1] = level(l - 0.344136f * u - 0.714136f * v);
        p[2 - first] = level(l + 1.772f * u);
      }
    }
  });
}

}  // namespace robot_devices
