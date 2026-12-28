#include "imaging/lens.h"

#include <cmath>

namespace robot_devices {
namespace {

constexpr int kStep = 8;            // pas de la grille : l'interpolation reste exacte au centième de pixel
constexpr double kMaxOverscan = 3;

struct Ray {
  double x, y;
};

Ray Distort(const std::array<double, 5>& k, const Ray& ray) {
  const double r2 = ray.x * ray.x + ray.y * ray.y;
  const double radial = 1 + r2 * (k[0] + r2 * (k[1] + r2 * k[4]));
  return {ray.x * radial + 2 * k[2] * ray.x * ray.y + k[3] * (r2 + 2 * ray.x * ray.x),
          ray.y * radial + k[2] * (r2 + 2 * ray.y * ray.y) + 2 * k[3] * ray.x * ray.y};
}

// Inverse la distorsion par la méthode de Newton ; faux si elle ne converge pas
bool Undistort(const std::array<double, 5>& k, const Ray& target, Ray& ray) {
  for (int i = 0; i < 50; i++) {
    const Ray at = Distort(k, ray);
    const double ex = target.x - at.x, ey = target.y - at.y;
    if (std::hypot(ex, ey) < 1e-9) return true;
    constexpr double h = 1e-6;
    const Ray dx = Distort(k, {ray.x + h, ray.y}), dy = Distort(k, {ray.x, ray.y + h});
    const double a = (dx.x - at.x) / h, b = (dy.x - at.x) / h, c = (dx.y - at.y) / h, d = (dy.y - at.y) / h;
    const double det = a * d - b * c;
    if (det < 1e-3) return false;  // au-delà, l'image se replie sur elle-même
    ray.x += (d * ex - b * ey) / det;
    ray.y += (a * ey - c * ex) / det;
  }
  return false;
}

// Couleurs RGBA bilinéaires de 8 positions
__m256i Sample8(const ConstImage& image, __m256 x, __m256 y) {
  const __m256 zero = _mm256_setzero_ps();
  x = _mm256_min_ps(_mm256_max_ps(x, zero), _mm256_set1_ps(image.width - 1.001f));
  y = _mm256_min_ps(_mm256_max_ps(y, zero), _mm256_set1_ps(image.height - 1.001f));
  const __m256i ix = _mm256_cvttps_epi32(x), iy = _mm256_cvttps_epi32(y);
  const __m256 scale = _mm256_set1_ps(256);
  const __m256i fx = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_sub_ps(x, _mm256_cvtepi32_ps(ix)), scale));
  const __m256i fy = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_sub_ps(y, _mm256_cvtepi32_ps(iy)), scale));
  const __m256i index = _mm256_add_epi32(_mm256_mullo_epi32(iy, _mm256_set1_epi32(image.width)), ix);
  const int* base = reinterpret_cast<const int*>(image.data);
  const __m256i a = _mm256_i32gather_epi32(base, index, 4), b = _mm256_i32gather_epi32(base + 1, index, 4);
  const __m256i c = _mm256_i32gather_epi32(base + image.width, index, 4);
  const __m256i d = _mm256_i32gather_epi32(base + image.width + 1, index, 4);
  const __m256i spread = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 8, 9, 8, 9, 8, 9, 8, 9));
  const __m256i none = _mm256_setzero_si256(), round = _mm256_set1_epi16(128);
  const auto half = [&](auto unpack, __m256i wx, __m256i wy) {
    const auto mix = [&](__m256i p, __m256i q, __m256i w) {
      const __m256i inverse = _mm256_sub_epi16(_mm256_set1_epi16(256), w);
      const __m256i sum = _mm256_add_epi16(_mm256_mullo_epi16(p, inverse), _mm256_mullo_epi16(q, w));
      return _mm256_srli_epi16(_mm256_adds_epu16(sum, round), 8);
    };
    return mix(mix(unpack(a), unpack(b), wx), mix(unpack(c), unpack(d), wx), wy);
  };
  const __m256i wx_low = _mm256_shuffle_epi8(_mm256_unpacklo_epi32(fx, fx), spread);
  const __m256i wy_low = _mm256_shuffle_epi8(_mm256_unpacklo_epi32(fy, fy), spread);
  const __m256i wx_high = _mm256_shuffle_epi8(_mm256_unpackhi_epi32(fx, fx), spread);
  const __m256i wy_high = _mm256_shuffle_epi8(_mm256_unpackhi_epi32(fy, fy), spread);
  const __m256i low = half([&](__m256i v) { return _mm256_unpacklo_epi8(v, none); }, wx_low, wy_low);
  const __m256i high =
      half([&](__m256i v) { return _mm256_unpackhi_epi8(v, none); }, wx_high, wy_high);
  return _mm256_packus_epi16(low, high);
}

}  // namespace

LensWarp::LensWarp(const Pinhole& output, int width, int height, const std::array<double, 5>& distortion,
                   double aberration)
    : lens_(output),
      width_(width),
      height_(height),
      columns_((width + kStep - 1) / kStep + 1),
      rows_((height + kStep - 1) / kStep + 1),
      aberration_(aberration),
      grid_(2 * static_cast<size_t>(columns_) * rows_) {
  double reach_x = 0, reach_y = 0;
  for (int j = 0; j < rows_ && valid_; j++) {
    for (int i = 0; i < columns_; i++) {
      const Ray target{(i * kStep + 0.5 - lens_.cx) / lens_.focal, (j * kStep + 0.5 - lens_.cy) / lens_.focal};
      // Départ proche de la solution : on avance du centre vers le point visé
      Ray ray{0, 0};
      for (int step = 1; step <= 8 && valid_; step++) {
        valid_ = Undistort(distortion, {target.x * step / 8, target.y * step / 8}, ray);
      }
      if (!valid_) return;
      grid_[2 * (static_cast<size_t>(j) * columns_ + i)] = static_cast<float>(ray.x);
      grid_[2 * (static_cast<size_t>(j) * columns_ + i) + 1] = static_cast<float>(ray.y);
      // Seule la partie de la grille située dans l'image compte pour la taille du rendu
      if (i * kStep <= width + kStep / 2 && j * kStep <= height + kStep / 2) {
        reach_x = std::max(reach_x, std::abs(ray.x) * lens_.focal / (width / 2.0));
        reach_y = std::max(reach_y, std::abs(ray.y) * lens_.focal / (height / 2.0));
      }
    }
  }
  overscan_ = std::max(1.0, std::max(reach_x, reach_y) * (1 + std::abs(aberration)));
  valid_ = overscan_ <= kMaxOverscan;
}

void LensWarp::Apply(const ConstImage& in, const Image& out, ThreadPool& pool) const {
  const float focal = static_cast<float>(lens_.focal);
  const float cx = static_cast<float>(lens_.cx + (in.width - width_) / 2.0 - 0.5);
  const float cy = static_cast<float>(lens_.cy + (in.height - height_) / 2.0 - 0.5);
  const __m256 fraction = _mm256_setr_ps(0, 0.125f, 0.25f, 0.375f, 0.5f, 0.625f, 0.75f, 0.875f);
  const __m256 ox = _mm256_set1_ps(cx), oy = _mm256_set1_ps(cy);
  pool.For(height_, 16, [&](int begin, int end) {
    for (int y = begin; y < end; y++) {
      const float* top = &grid_[2 * static_cast<size_t>(y / kStep) * columns_];
      const float* bottom = top + 2 * static_cast<size_t>(columns_);
      const float t = static_cast<float>(y % kStep) / kStep;
      const auto at = [&](int i, int axis) {
        return focal * ((1 - t) * top[2 * i + axis] + t * bottom[2 * i + axis]);
      };
      for (int x = 0; x < width_; x += 8) {
        const int i = x / kStep;
        const float x0 = at(i, 0), x1 = at(i + 1, 0), y0 = at(i, 1), y1 = at(i + 1, 1);
        const __m256 rx = _mm256_fmadd_ps(_mm256_set1_ps(x1 - x0), fraction, _mm256_set1_ps(x0));
        const __m256 ry = _mm256_fmadd_ps(_mm256_set1_ps(y1 - y0), fraction, _mm256_set1_ps(y0));
        __m256i color = Sample8(in, _mm256_add_ps(rx, ox), _mm256_add_ps(ry, oy));
        if (aberration_ != 0) {
          const auto channel = [&](float scale, int mask) {
            const __m256 s = _mm256_set1_ps(scale);
            const __m256i other = Sample8(in, _mm256_fmadd_ps(rx, s, ox), _mm256_fmadd_ps(ry, s, oy));
            color = _mm256_blendv_epi8(color, other, _mm256_set1_epi32(mask));
          };
          channel(1 - static_cast<float>(aberration_), 0x000000FF);  // rouge agrandi
          channel(1 + static_cast<float>(aberration_), 0x00FF0000);  // bleu réduit
        }
        alignas(32) uint8_t block[32];
        _mm256_store_si256(reinterpret_cast<__m256i*>(block), color);
        std::memcpy(out.Row(y) + 4 * static_cast<size_t>(x), block, 4 * static_cast<size_t>(std::min(8, width_ - x)));
      }
    }
  });
}

}  // namespace robot_devices
