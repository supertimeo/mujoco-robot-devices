#include "imaging/develop.h"

#include <array>
#include <cmath>

#include "common/random.h"

namespace robot_devices {
namespace {

constexpr int kPad = 16;            // marge des lignes, pour les noyaux et les lectures de 8 valeurs
constexpr int kNoiseSize = 1 << 17;
constexpr int kGammaSize = 4096;
constexpr float kDeviation = 32;    // écart-type des tirages stockés sur 8 bits : bornés à 4 écarts-types
constexpr int kChunk = 40;          // lignes traitées d'affilée par un thread

__m256 Load(const float* p) { return _mm256_loadu_ps(p); }

// Prolonge les bords d'une ligne dans ses marges. Un miroir de période 2 garde l'alternance des couleurs de Bayer
void PadRow(float* row, int width, bool mirror) {
  for (int i = 1; i <= kPad; i++) {
    row[-i] = mirror ? row[std::min(i, width - 1)] : row[0];
    row[width - 1 + i] = mirror ? row[std::max(width - 1 - i, 0)] : row[width - 1];
  }
}

int Mirror(int y, int height) {
  if (y < 0) y = -y;
  if (y >= height) y = 2 * height - 2 - y;
  return std::clamp(y, 0, height - 1);
}

void PackRow(const float* r, const float* g, const float* b, uint8_t* out, int width, int channels, bool bgr) {
  if (bgr) std::swap(r, b);
  const __m256 scale = _mm256_set1_ps(255);
  const __m256i alpha = _mm256_set1_epi32(static_cast<int>(0xFF000000));
  const __m256i drop_alpha = _mm256_broadcastsi128_si256(
      _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1));
  const auto quantize = [&](const float* p) {
    const __m256i v = _mm256_cvtps_epi32(_mm256_mul_ps(Load(p), scale));
    return _mm256_min_epi32(_mm256_max_epi32(v, _mm256_setzero_si256()), _mm256_set1_epi32(255));
  };
  for (int x = 0; x < width; x += 8) {
    const __m256i rgba = _mm256_or_si256(
        _mm256_or_si256(quantize(r + x), _mm256_slli_epi32(quantize(g + x), 8)),
        _mm256_or_si256(_mm256_slli_epi32(quantize(b + x), 16), alpha));
    alignas(32) uint8_t block[32];
    const int count = std::min(8, width - x);
    if (channels == 4) {
      _mm256_store_si256(reinterpret_cast<__m256i*>(block), rgba);
      std::memcpy(out + 4 * static_cast<size_t>(x), block, 4 * static_cast<size_t>(count));
    } else {
      const __m256i rgb = _mm256_shuffle_epi8(rgba, drop_alpha);
      _mm_store_si128(reinterpret_cast<__m128i*>(block), _mm256_castsi256_si128(rgb));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(block + 12), _mm256_extracti128_si256(rgb, 1));
      std::memcpy(out + 3 * static_cast<size_t>(x), block, 3 * static_cast<size_t>(count));
    }
  }
}

}  // namespace

Developer::Developer(const CameraParams& params, int width, int height) : p_(params), width_(width), height_(height) {
  const int radius = p_.lens_blur > 0 ? static_cast<int>(std::ceil(3 * p_.lens_blur)) : 0;
  float total = 0;
  for (int i = 0; i <= radius; i++) {
    kernel_.push_back(radius ? static_cast<float>(std::exp(-0.5 * i * i / (p_.lens_blur * p_.lens_blur))) : 1.0f);
    total += i ? 2 * kernel_[i] : kernel_[i];
  }
  for (float& k : kernel_) k /= total;

  if (p_.gamma != 1) {
    for (int i = 0; i <= kGammaSize + 1; i++) {
      gamma_.push_back(static_cast<float>(std::pow(std::min(1.0, i / static_cast<double>(kGammaSize)), 1 / p_.gamma)));
    }
  }

  noise_.resize(kNoiseSize + static_cast<size_t>(width) + 2 * kPad);
  double square = 0;
  for (int i = 0; i < kNoiseSize; i++) {
    const double value = std::clamp(std::round(Random(p_.seed, 1, i).Gaussian() * kDeviation), -127.0, 127.0);
    noise_[i] = static_cast<int8_t>(value);
    square += value * value;
  }
  noise_scale_ = static_cast<float>(1 / std::sqrt(square / kNoiseSize));
  std::copy_n(noise_.begin(), noise_.size() - kNoiseSize, noise_.begin() + kNoiseSize);

  dead_.resize(height);
  if (p_.dead_pixels > 0) {
    for (int y = 0; y < height; y++) {
      for (int x = 0; x < width; x++) {
        Random random(p_.seed, 2, static_cast<uint64_t>(y) * width + x);
        if (random.Uniform() >= p_.dead_pixels) continue;
        // Pixel bloqué au noir ou au blanc ; sans matrice de Bayer, une seule des trois couleurs est touchée
        const float stuck = random.Uniform() < 0.5 ? 0.0f : 1.0f;
        DeadPixel dead{x, {-1, -1, -1}};
        dead.value[static_cast<int>(random.Uniform() * 3)] = stuck;
        if (p_.bayer) dead.value[0] = stuck;
        dead_[y].push_back(dead);
      }
    }
  }
}

// Lignes intermédiaires d'un morceau d'image. Chaque étape garde ses dernières lignes, calculées à la demande
struct Developer::Rows {
  template <int kPlanes>
  struct Cache {
    int count, stride;
    std::vector<float> data;
    std::vector<int> tag;
    Cache(int rows, int width)
        : count(rows), stride((width + 2 * kPad + 15) / 16 * 16),
          data(static_cast<size_t>(stride) * kPlanes * rows), tag(rows, -1) {}
    float* Plane(int y, int plane) { return &data[static_cast<size_t>(stride) * (kPlanes * (y % count) + plane) + kPad]; }
    // Vrai si la ligne doit être calculée
    bool Claim(int y) { return std::exchange(tag[y % count], y) != y; }
  };

  const Developer& dev;
  const ConstImage& in;
  const float brightness, noise_gain;
  const uint64_t frame;
  const int width, height, radius;
  Cache<3> unpacked, optical, tone;
  Cache<1> raw, luma;

  Rows(const Developer& developer, const ConstImage& image, double exposure, uint64_t frame_index)
      : dev(developer), in(image),
        brightness(static_cast<float>(developer.p_.brightness * exposure)),
        // Assombrir revient à poser moins longtemps ; éclaircir, à amplifier le signal et son bruit
        noise_gain(static_cast<float>(developer.p_.full_well > 0
                                          ? developer.p_.gain * std::max(1.0, exposure) / developer.p_.full_well : 0)),
        frame(frame_index), width(developer.width_), height(developer.height_),
        radius(static_cast<int>(developer.kernel_.size()) - 1),
        unpacked(2 * radius + 1, width), optical(1, width), tone(3, width), raw(3, width), luma(3, width) {}

  // Couleurs séparées, lissées horizontalement
  void Unpack(int y) {
    if (!unpacked.Claim(y)) return;
    const uint8_t* source = in.Row(y);
    const __m256 scale = _mm256_set1_ps(1 / 255.0f);
    const __m256i mask = _mm256_set1_epi32(255);
    float* planes[3];
    for (int c = 0; c < 3; c++) planes[c] = radius ? optical.Plane(0, c) : unpacked.Plane(y, c);
    if (radius) optical.tag[0] = -1;  // la ligne optique sert ici de tampon
    const auto split = [&](__m256i v, int x) {
      const auto store = [&](int c, __m256i w) {
        _mm256_storeu_ps(planes[c] + x, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(w, mask)), scale));
      };
      store(0, v);
      store(1, _mm256_srli_epi32(v, 8));
      store(2, _mm256_srli_epi32(v, 16));
    };
    int x = 0;
    for (; x + 8 <= width; x += 8) split(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(source + 4 * x)), x);
    if (x < width) {
      alignas(32) uint8_t block[32] = {};
      std::memcpy(block, source + 4 * x, 4 * static_cast<size_t>(width - x));
      split(_mm256_load_si256(reinterpret_cast<const __m256i*>(block)), x);
    }
    if (!radius) return;
    const float* k = dev.kernel_.data();
    for (int c = 0; c < 3; c++) {
      const float* p = planes[c];
      PadRow(planes[c], width, false);
      float* out = unpacked.Plane(y, c);
      for (x = 0; x < width; x += 8) {
        __m256 sum = _mm256_mul_ps(Load(p + x), _mm256_set1_ps(k[0]));
        for (int i = 1; i <= radius; i++) {
          sum = _mm256_fmadd_ps(_mm256_add_ps(Load(p + x - i), Load(p + x + i)), _mm256_set1_ps(k[i]), sum);
        }
        _mm256_storeu_ps(out + x, sum);
      }
    }
  }

  // Lumière reçue par le capteur : flou vertical, vignettage, luminosité
  const float* Optical(int y, int c) {
    for (int i = -radius; i <= radius; i++) Unpack(std::clamp(y + i, 0, height - 1));
    if (optical.tag[0] != y) {
      optical.tag[0] = y;
      const float* k = dev.kernel_.data();
      const float falloff = static_cast<float>((1 / std::sqrt(1 - dev.p_.vignetting) - 1) /
                                               (0.25 * (static_cast<double>(width) * width + static_cast<double>(height) * height)));
      const float dy = y + 0.5f - 0.5f * height;
      const __m256 base = _mm256_set1_ps(1 + falloff * dy * dy), slope = _mm256_set1_ps(falloff);
      const __m256 step = _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7), light = _mm256_set1_ps(brightness);
      const bool shade = falloff > 0;
      for (int plane = 0; plane < 3; plane++) {
        const float* center = unpacked.Plane(y, plane);
        const float *above[16], *below[16];
        for (int i = 1; i <= radius; i++) {
          above[i] = unpacked.Plane(std::max(y - i, 0), plane);
          below[i] = unpacked.Plane(std::min(y + i, height - 1), plane);
        }
        float* out = optical.Plane(0, plane);
        for (int x = 0; x < width; x += 8) {
          __m256 v = _mm256_mul_ps(Load(center + x), _mm256_set1_ps(k[0]));
          for (int i = 1; i <= radius; i++) {
            v = _mm256_fmadd_ps(_mm256_add_ps(Load(above[i] + x), Load(below[i] + x)), _mm256_set1_ps(k[i]), v);
          }
          if (shade) {
            // Chute en 1 / (1 + a r²)², proche de la loi en cos⁴
            const __m256 dx = _mm256_add_ps(_mm256_set1_ps(x + 0.5f - 0.5f * width), step);
            const __m256 d = _mm256_fmadd_ps(_mm256_mul_ps(dx, dx), slope, base);
            v = _mm256_div_ps(v, _mm256_mul_ps(d, d));
          }
          _mm256_storeu_ps(out + x, _mm256_mul_ps(v, light));
        }
      }
    }
    return optical.Plane(0, c);
  }

  // Bruit d'une ligne de capteur, puis saturation
  void Expose(float* row, int y, int channel) {
    const CameraParams& p = dev.p_;
    const auto draw = [](uint64_t seed, uint64_t sample, uint64_t item) {
      return static_cast<size_t>(Mix(Mix(Mix(seed) ^ sample) ^ item) % kNoiseSize);
    };
    const auto load = [](const int8_t* t) {
      return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(t))));
    };
    const uint64_t line = 3 * static_cast<uint64_t>(y) + channel;
    if (p.fixed_noise > 0) {
      const int8_t* pattern = &dev.noise_[draw(p.seed, 3, line)];
      const __m256 scale = _mm256_set1_ps(static_cast<float>(p.fixed_noise) * dev.noise_scale_);
      for (int x = 0; x < width; x += 8) {
        const __m256 v = Load(row + x);
        _mm256_storeu_ps(row + x, _mm256_fmadd_ps(_mm256_mul_ps(load(pattern + x), scale), v, v));
      }
    }
    if (noise_gain > 0) {
      // Bruit de photons (variance = signal en électrons) et bruit de lecture
      const int8_t* random = &dev.noise_[draw(p.seed, 4 + frame, line)];
      const __m256 photon = _mm256_set1_ps(noise_gain);
      const __m256 read = _mm256_set1_ps(noise_gain * noise_gain * static_cast<float>(p.read_noise * p.read_noise) + 1e-12f);
      const __m256 scale = _mm256_set1_ps(dev.noise_scale_), zero = _mm256_setzero_ps();
      for (int x = 0; x < width; x += 8) {
        const __m256 v = Load(row + x);
        const __m256 variance = _mm256_fmadd_ps(_mm256_max_ps(v, zero), photon, read);
        const __m256 deviation = _mm256_mul_ps(variance, _mm256_rsqrt_ps(variance));
        _mm256_storeu_ps(row + x, _mm256_fmadd_ps(_mm256_mul_ps(load(random + x), scale), deviation, v));
      }
    }
    const __m256 one = _mm256_set1_ps(1), zero = _mm256_setzero_ps();
    for (int x = 0; x < width; x += 8) {
      _mm256_storeu_ps(row + x, _mm256_min_ps(_mm256_max_ps(Load(row + x), zero), one));
    }
    for (const DeadPixel& dead : dev.dead_[y]) {
      const float value = dead.value[p.bayer ? 0 : channel];
      if (value >= 0) row[dead.x] = value;
    }
  }

  // Ligne brute derrière la matrice RGGB
  const float* Raw(int y) {
    if (raw.Claim(y)) {
      const float* green = Optical(y, 1);
      const float* other = Optical(y, y % 2 ? 2 : 0);
      float* out = raw.Plane(y, 0);
      // Ligne paire : R V R V ; ligne impaire : V B V B
      const int greens = y % 2 ? 0x55 : 0xAA;
      for (int x = 0; x < width; x += 8) {
        const __m256 a = Load(other + x), b = Load(green + x);
        _mm256_storeu_ps(out + x, greens == 0x55 ? _mm256_blend_ps(a, b, 0x55) : _mm256_blend_ps(a, b, 0xAA));
      }
      Expose(out, y, 0);
      PadRow(out, width, true);
    }
    return raw.Plane(y, 0);
  }

  // Couleurs finales entre 0 et 1, avant netteté
  void Tone(int y) {
    if (!tone.Claim(y)) return;
    float* out[3] = {tone.Plane(y, 0), tone.Plane(y, 1), tone.Plane(y, 2)};
    if (dev.p_.bayer) {
      Demosaic(y, out);
    } else {
      for (int c = 0; c < 3; c++) {
        const float* source = Optical(y, c);
        std::copy_n(source, width, out[c]);
        Expose(out[c], y, c);
      }
    }
    const __m256 one = _mm256_set1_ps(1), size = _mm256_set1_ps(kGammaSize);
    const bool curve = !dev.gamma_.empty();
    for (int c = 0; c < 3; c++) {
      const __m256 balance = _mm256_set1_ps(static_cast<float>(dev.p_.white_balance[c]));
      if (!curve && dev.p_.white_balance[c] == 1) continue;
      for (int x = 0; x < width; x += 8) {
        __m256 v = _mm256_min_ps(_mm256_mul_ps(Load(out[c] + x), balance), one);
        if (curve) {
          const __m256 position = _mm256_mul_ps(v, size);
          const __m256i index = _mm256_cvttps_epi32(position);
          const __m256 low = _mm256_i32gather_ps(dev.gamma_.data(), index, 4);
          const __m256 high = _mm256_i32gather_ps(dev.gamma_.data() + 1, index, 4);
          v = _mm256_fmadd_ps(_mm256_sub_ps(high, low), _mm256_sub_ps(position, _mm256_cvtepi32_ps(index)), low);
        }
        _mm256_storeu_ps(out[c] + x, v);
      }
    }
  }

  // Dématriçage bilinéaire
  void Demosaic(int y, float* out[3]) {
    const float* up = Raw(Mirror(y - 1, height));
    const float* down = Raw(Mirror(y + 1, height));
    const float* row = Raw(y);
    const __m256 half = _mm256_set1_ps(0.5f), quarter = _mm256_set1_ps(0.25f);
    float* same = out[y % 2 ? 2 : 0];   // couleur présente sur la ligne, avec le vert
    float* cross = out[y % 2 ? 0 : 2];  // couleur présente sur les lignes voisines
    for (int x = 0; x < width; x += 8) {
      const __m256 center = Load(row + x);
      const __m256 sides = _mm256_add_ps(Load(row + x - 1), Load(row + x + 1));
      const __m256 vertical = _mm256_add_ps(Load(up + x), Load(down + x));
      const __m256 corners = _mm256_mul_ps(_mm256_add_ps(_mm256_add_ps(Load(up + x - 1), Load(up + x + 1)),
                                                         _mm256_add_ps(Load(down + x - 1), Load(down + x + 1))), quarter);
      const __m256 beside = _mm256_mul_ps(sides, half), over = _mm256_mul_ps(vertical, half);
      const __m256 around = _mm256_mul_ps(_mm256_add_ps(sides, vertical), quarter);
      // Pixels verts en colonne impaire sur les lignes paires, paire sur les lignes impaires
      const auto pick = [&](__m256 at_color, __m256 at_green) {
        return y % 2 ? _mm256_blend_ps(at_color, at_green, 0x55) : _mm256_blend_ps(at_color, at_green, 0xAA);
      };
      _mm256_storeu_ps(out[1] + x, pick(around, center));
      _mm256_storeu_ps(same + x, pick(center, beside));
      _mm256_storeu_ps(cross + x, pick(corners, over));
    }
  }

  const float* Luma(int y) {
    if (luma.Claim(y)) {
      Tone(y);
      const float *r = tone.Plane(y, 0), *g = tone.Plane(y, 1), *b = tone.Plane(y, 2);
      float* out = luma.Plane(y, 0);
      for (int x = 0; x < width; x += 8) {
        const __m256 v = _mm256_fmadd_ps(Load(r + x), _mm256_set1_ps(0.299f),
                                         _mm256_fmadd_ps(Load(g + x), _mm256_set1_ps(0.587f),
                                                         _mm256_mul_ps(Load(b + x), _mm256_set1_ps(0.114f))));
        _mm256_storeu_ps(out + x, v);
      }
      PadRow(out, width, false);
    }
    return luma.Plane(y, 0);
  }

  void Finish(int y, uint8_t* out, int channels) {
    if (dev.p_.sharpness > 0) {
      const float* up = Luma(std::max(y - 1, 0));
      const float* row = Luma(y);
      const float* down = Luma(std::min(y + 1, height - 1));
      const __m256 amount = _mm256_set1_ps(static_cast<float>(dev.p_.sharpness)), ninth = _mm256_set1_ps(1 / 9.0f);
      alignas(32) float buffer[3][8];
      const float *r = tone.Plane(y, 0), *g = tone.Plane(y, 1), *b = tone.Plane(y, 2);
      for (int x = 0; x < width; x += 8) {
        const auto sum3 = [x](const float* p) {
          return _mm256_add_ps(_mm256_add_ps(Load(p + x - 1), Load(p + x)), Load(p + x + 1));
        };
        const __m256 mean = _mm256_mul_ps(_mm256_add_ps(_mm256_add_ps(sum3(up), sum3(row)), sum3(down)), ninth);
        const __m256 detail = _mm256_mul_ps(_mm256_sub_ps(Load(row + x), mean), amount);
        _mm256_store_ps(buffer[0], _mm256_add_ps(Load(r + x), detail));
        _mm256_store_ps(buffer[1], _mm256_add_ps(Load(g + x), detail));
        _mm256_store_ps(buffer[2], _mm256_add_ps(Load(b + x), detail));
        PackRow(buffer[0], buffer[1], buffer[2], out + static_cast<size_t>(channels) * x, std::min(8, width - x), channels,
                dev.p_.bgr);
      }
    } else {
      Tone(y);
      PackRow(tone.Plane(y, 0), tone.Plane(y, 1), tone.Plane(y, 2), out, width, channels, dev.p_.bgr);
    }
  }
};

double Developer::Apply(const ConstImage& in, uint8_t* out, int channels, double exposure, uint64_t frame,
                        ThreadPool& pool) const {
  const int red = p_.bgr ? 2 : 0;
  std::atomic<uint64_t> total{0}, samples{0};
  pool.For(height_, kChunk, [&](int begin, int end) {
    Rows rows(*this, in, exposure, frame);
    uint64_t sum = 0, count = 0;
    for (int y = begin; y < end; y++) {
      uint8_t* line = out + static_cast<size_t>(y) * width_ * channels;
      rows.Finish(y, line, channels);
      if (p_.auto_exposure && y % 8 == 0) {
        for (int x = 0; x < width_; x += 8, count++) {
          const uint8_t* pixel = line + static_cast<size_t>(channels) * x;
          sum += 299 * pixel[red] + 587 * pixel[1] + 114 * pixel[2 - red];
        }
      }
    }
    total += sum;
    samples += count;
  });
  return samples ? static_cast<double>(total) / (static_cast<double>(samples) * 255000) : 0;
}

void CopyImage(const ConstImage& in, uint8_t* out, int channels, bool bgr, ThreadPool& pool) {
  const __m256i order = _mm256_broadcastsi128_si256(
      channels == 4 ? (bgr ? _mm_setr_epi8(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15)
                           : _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15))
                    : (bgr ? _mm_setr_epi8(2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1)
                           : _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1)));
  pool.For(in.height, 64, [&](int begin, int end) {
    for (int y = begin; y < end; y++) {
      const uint8_t* source = in.Row(y);
      uint8_t* target = out + static_cast<size_t>(y) * in.width * channels;
      alignas(32) uint8_t block[32] = {};
      for (int x = 0; x < in.width; x += 8) {
        const size_t count = std::min(8, in.width - x);
        std::memcpy(block, source + 4 * static_cast<size_t>(x), 4 * count);
        const __m256i pixels = _mm256_shuffle_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(block)), order);
        _mm_store_si128(reinterpret_cast<__m128i*>(block), _mm256_castsi256_si128(pixels));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(block + 4 * channels), _mm256_extracti128_si256(pixels, 1));
        std::memcpy(target + static_cast<size_t>(x) * channels, block, count * channels);
      }
    }
  });
}

}  // namespace robot_devices
