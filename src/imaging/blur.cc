#include "imaging/blur.h"

#include <cmath>

namespace robot_devices {
namespace {

constexpr int kTile = 16;            // côté des zones (px)
constexpr int kBlockRows = 4;        // lignes partageant le même noyau
constexpr float kInvisible = 0.15f;  // flou négligé (px)
constexpr float kUneven = 0.5f;      // rupture du flou entre points voisins qui impose un calcul pixel par pixel (px)

// Applique le même noyau à un bloc entier. Faux si le noyau sort de l'image
bool ConvolveBlock(const ConstImage& in, const Image& out, int x0, int y0, int width, int rows, const Kernel& kernel,
                   float shift_x, float shift_y) {
  struct Tap {
    ptrdiff_t offset;
    __m256i wx, top, bottom;
  };
  Tap taps[kMaxTaps];
  const ptrdiff_t stride = 4 * static_cast<ptrdiff_t>(in.width);
  for (int i = 0; i < kernel.count; i++) {
    const float x = kernel.x[i] + shift_x, y = kernel.y[i] + shift_y;
    const int ix = Floor(x), iy = Floor(y);
    if (x0 + ix < 0 || x0 + ix + kTile + 1 > in.width || y0 + iy < 0 || y0 + iy + rows + 1 > in.height) return false;
    const int fx = static_cast<int>((x - ix) * 64 + 0.5f);
    // Poids horizontaux sur 64 (128 dépasserait un octet signé), verticaux en Q15 : le total vaut 128 fois la moyenne
    const float unit = 65536.0f / kernel.count, fy = y - iy;
    taps[i].offset = iy * stride + 4 * static_cast<ptrdiff_t>(ix);
    taps[i].wx = _mm256_set1_epi16(static_cast<short>((64 - fx) | fx << 8));
    taps[i].top = _mm256_set1_epi16(static_cast<short>(std::min(32767.0f, unit * (1 - fy))));
    taps[i].bottom = _mm256_set1_epi16(static_cast<short>(std::min(32767.0f, unit * fy)));
  }
  const __m256i half = _mm256_set1_epi16(64);
  for (int row = 0; row < rows; row++) {
    const uint8_t* source = in.Row(y0 + row) + 4 * static_cast<size_t>(x0);
    uint8_t* target = out.Row(y0 + row) + 4 * static_cast<size_t>(x0);
    alignas(32) uint8_t block[4 * kTile];
    for (int half_block = 0; half_block < 2; half_block++) {
      __m256i low = half, high = half;
      for (int i = 0; i < kernel.count; i++) {
        const uint8_t* p = source + taps[i].offset + 32 * half_block;
        const auto load = [](const uint8_t* q) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q)); };
        const __m256i a = load(p), b = load(p + 4), c = load(p + stride), d = load(p + stride + 4);
        const auto blend = [&](__m256i ab, __m256i cd) {
          return _mm256_add_epi16(_mm256_mulhrs_epi16(_mm256_maddubs_epi16(ab, taps[i].wx), taps[i].top),
                                  _mm256_mulhrs_epi16(_mm256_maddubs_epi16(cd, taps[i].wx), taps[i].bottom));
        };
        low = _mm256_adds_epi16(low, blend(_mm256_unpacklo_epi8(a, b), _mm256_unpacklo_epi8(c, d)));
        high = _mm256_adds_epi16(high, blend(_mm256_unpackhi_epi8(a, b), _mm256_unpackhi_epi8(c, d)));
      }
      _mm256_store_si256(reinterpret_cast<__m256i*>(block + 32 * half_block),
                         _mm256_packus_epi16(_mm256_srli_epi16(low, 7), _mm256_srli_epi16(high, 7)));
    }
    std::memcpy(target, block, 4 * static_cast<size_t>(width));
  }
  return true;
}

// Même calcul pixel par pixel, bords prolongés
void ConvolvePixels(const ConstImage& in, const Image& out, int x0, int y0, int width, int rows, const Kernel& kernel,
                    float shift_x, float shift_y) {
  const __m128 weight = _mm_set1_ps(1.0f / kernel.count);
  for (int y = y0; y < y0 + rows; y++) {
    for (int x = x0; x < x0 + width; x++) {
      __m128 sum = _mm_setzero_ps();
      for (int i = 0; i < kernel.count; i++) {
        sum = _mm_add_ps(sum, Sample(in, x + shift_x + kernel.x[i], y + shift_y + kernel.y[i]));
      }
      Store(out.Row(y) + 4 * static_cast<size_t>(x), _mm_mul_ps(sum, weight));
    }
  }
}

// Champ de flou interpolé à une position de l'image
BlurCell Interpolate(const BlurField& field, double x, double y) {
  const float u = std::clamp(static_cast<float>((x + 0.5) * field.scale + field.offset_x - 0.5), 0.0f,
                             static_cast<float>(field.width - 1));
  const float v = std::clamp(static_cast<float>((y + 0.5) * field.scale + field.offset_y - 0.5), 0.0f,
                             static_cast<float>(field.height - 1));
  const int iu = std::min(static_cast<int>(u), std::max(field.width - 2, 0));
  const int iv = std::min(static_cast<int>(v), std::max(field.height - 2, 0));
  const int du = field.width > 1, dv = field.height > 1;
  const float fu = u - iu, fv = v - iv;
  const BlurCell &a = field.At(iu, iv), &b = field.At(iu + du, iv), &c = field.At(iu, iv + dv),
                 &d = field.At(iu + du, iv + dv);
  const auto mix = [&](float BlurCell::* member) {
    return (1 - fv) * ((1 - fu) * a.*member + fu * b.*member) + fv * ((1 - fu) * c.*member + fu * d.*member);
  };
  return {mix(&BlurCell::vx), mix(&BlurCell::vy), mix(&BlurCell::coc), a.depth};
}

}  // namespace

int BlurPass::EdgeReach(const Tile& tile) { return static_cast<int>(tile.reach) + 4; }

void BlurPass::Tile::Merge(const Tile& other) {
  jump = std::max(jump, other.jump);
  if (other.reach > reach) {
    reach = other.reach;
    wide = other.wide;
  }
  if (other.least < least) {
    least = other.least;
    narrow = other.narrow;
  }
  if (other.front.depth < front.depth) front = other.front;
}

void BlurPass::BuildTiles(const ConstImage& in, const BlurField& field, const Shutter& shutter, ThreadPool& pool) {
  columns_ = (in.width + kTile - 1) / kTile;
  rows_ = (in.height + kTile - 1) / kTile;
  tiles_.resize(static_cast<size_t>(columns_) * rows_);
  const auto range = [](int tile, double scale, double offset, int limit) {
    const int first = static_cast<int>(std::floor(tile * kTile * scale + offset - 0.5));
    const int last = static_cast<int>(std::ceil((tile + 1) * kTile * scale + offset - 0.5));
    return std::pair(std::clamp(first, 0, limit - 1), std::clamp(last, 0, limit - 1));
  };
  pool.For(rows_, 4, [&](int begin, int end) {
    for (int ty = begin; ty < end; ty++) {
      const auto [v0, v1] = range(ty, field.scale, field.offset_y, field.height);
      const double delay = std::abs((ty + 0.5) * kTile / in.height - 0.5) * shutter.rolling;
      for (int tx = 0; tx < columns_; tx++) {
        const auto [u0, u1] = range(tx, field.scale, field.offset_x, field.width);
        Tile tile{};
        tile.front.depth = 1e9f;
        const float hold = static_cast<float>(shutter.exposure / 2 + delay);
        float widest = -1;
        tile.least = 1e9f;
        for (int v = v0; v <= v1; v++) {
          for (int u = u0; u <= u1; u++) {
            const BlurCell& c = field.At(u, v);
            const auto jump = [&](const BlurCell& n) {
              const float change = (std::abs(c.vx - n.vx) + std::abs(c.vy - n.vy)) * hold + std::abs(c.coc - n.coc);
              tile.jump = std::max(tile.jump, change);
            };
            if (u < u1) jump(field.At(u + 1, v));
            if (v < v1) jump(field.At(u, v + 1));
            const float extent = std::sqrt(c.vx * c.vx + c.vy * c.vy) * hold + c.coc;
            if (extent > widest) {
              widest = extent;
              tile.wide = c;
            }
            if (extent < tile.least) {
              tile.least = extent;
              tile.narrow = c;
            }
            if (c.depth < tile.front.depth) tile.front = c;
            tile.reach = std::max(tile.reach, extent);
          }
        }
        tiles_[static_cast<size_t>(ty) * columns_ + tx] = tile;
      }
    }
  });

  // Une zone floue déborde sur ses voisines : chaque zone reçoit les flous qui peuvent l'atteindre
  largest_ = largest_disc_ = 0;
  for (const Tile& tile : tiles_) {
    largest_ = std::max(largest_, tile.reach);
    largest_disc_ = std::max({largest_disc_, tile.wide.coc, tile.narrow.coc, tile.front.coc});
  }
  spread_ = tiles_;
  for (int ty = 0; ty < rows_; ty++) {
    for (int tx = 0; tx < columns_; tx++) {
      const Tile& tile = tiles_[static_cast<size_t>(ty) * columns_ + tx];
      if (tile.reach < kInvisible) continue;
      const int radius = static_cast<int>(std::ceil(tile.reach / kTile));
      for (int y = std::max(ty - radius, 0); y <= std::min(ty + radius, rows_ - 1); y++) {
        for (int x = std::max(tx - radius, 0); x <= std::min(tx + radius, columns_ - 1); x++) {
          spread_[static_cast<size_t>(y) * columns_ + x].Merge(tile);
          spread_[static_cast<size_t>(ty) * columns_ + tx].Merge(tiles_[static_cast<size_t>(y) * columns_ + x]);
        }
      }
    }
  }
}

bool BlurPass::Apply(const ConstImage& in, const Image& out, const BlurField& field, const Shutter& shutter,
                     int samples, ThreadPool& pool) {
  BuildTiles(in, field, shutter, pool);
  if (largest_ < kInvisible) return false;

  // Disques trop grands pour le nombre d'échantillons : on part d'une image lissée, sinon les points se verraient
  ConstImage smooth = in;
  const float spacing = std::sqrt(3.1416f * largest_disc_ * largest_disc_ / std::min(2 * samples, kMaxTaps));
  if (spacing > kLargeDisc) {
    soft_.resize(4 * static_cast<size_t>(in.width) * in.height);
    const Image soft{soft_.data(), in.width, in.height};
    const float step = std::min(spacing / 2, 2.0f);
    const Kernel box{4, {-step, step, -step, step}, {-step, -step, step, step}};
    pool.For(in.height, 2 * kTile, [&](int begin, int end) {
      for (int y = begin; y < end; y += kBlockRows) {
        const int rows = std::min(kBlockRows, end - y);
        for (int x = 0; x < in.width; x += kTile) {
          const int width = std::min(kTile, in.width - x);
          if (!ConvolveBlock(in, soft, x, y, width, rows, box, 0, 0)) {
            ConvolvePixels(in, soft, x, y, width, rows, box, 0, 0);
          }
        }
      }
    });
    smooth = soft;
  }

  // Autour des ruptures, le champ est recalé sur les contours de l'image
  refine_.assign(tiles_.size(), 0);
  bool edges = false;
  for (int ty = 0; ty < rows_; ty++) {
    for (int tx = 0; tx < columns_; tx++) {
      const Tile& tile = spread_[static_cast<size_t>(ty) * columns_ + tx];
      if (tile.reach < kInvisible || tile.jump < kUneven) continue;
      edges = true;
      const int radius = (EdgeReach(tile) + 8 + kTile - 1) / kTile;
      for (int y = std::max(ty - radius, 0); y <= std::min(ty + radius, rows_ - 1); y++) {
        for (int x = std::max(tx - radius, 0); x <= std::min(tx + radius, columns_ - 1); x++) {
          refine_[static_cast<size_t>(y) * columns_ + x] = 1;
        }
      }
    }
  }
  if (edges) {
    layers_.Resize(static_cast<size_t>(in.width) * in.height);
    pool.For(static_cast<int>(refine_.size()), 32, [&](int begin, int end) {
      for (int i = begin; i < end; i++) {
        if (!refine_[i]) continue;
        const int x = i % columns_ * kTile, y = i / columns_ * kTile;
        const double delay = std::abs((y + 0.5 * kTile) / in.height - 0.5) * shutter.rolling;
        RefineTile(in, field, x, y, std::min(x + kTile, in.width), std::min(y + kTile, in.height),
                   static_cast<float>(shutter.exposure / 2 + delay), layers_);
      }
    });
  }

  const float exposure = static_cast<float>(shutter.exposure);
  const auto delay_of = [&](int y) { return static_cast<float>(((y + 0.5) / in.height - 0.5) * shutter.rolling); };
  pool.For(rows_, 1, [&](int begin, int end) {
    Kernel kernel;
    for (int ty = begin; ty < end; ty++) {
      const int y_end = std::min((ty + 1) * kTile, in.height);
      for (int tx = 0; tx < columns_; tx++) {
        const Tile& tile = spread_[static_cast<size_t>(ty) * columns_ + tx];
        const int x0 = tx * kTile, width = std::min(kTile, in.width - x0);
        if (tile.reach < kInvisible) {
          for (int y = ty * kTile; y < y_end; y++) {
            std::memcpy(out.Row(y) + 4 * static_cast<size_t>(x0), in.Row(y) + 4 * static_cast<size_t>(x0),
                        4 * static_cast<size_t>(width));
          }
          continue;
        }
        if (tile.jump < kUneven) {
          // Zone au flou régulier : un noyau par bloc
          for (int y = ty * kTile; y < y_end; y += kBlockRows) {
            const int rows = std::min(kBlockRows, y_end - y);
            const BlurCell cell = Interpolate(field, x0 + 0.5 * (width - 1), y + 0.5 * (rows - 1));
            const float delay = delay_of(y + rows / 2);
            BuildKernel(kernel, cell.vx * exposure, cell.vy * exposure, cell.coc, samples);
            const ConstImage& source = cell.coc > kLargeDisc ? smooth : in;
            const float sx = -cell.vx * delay, sy = -cell.vy * delay;
            if (!ConvolveBlock(source, out, x0, y, width, rows, kernel, sx, sy)) {
              ConvolvePixels(source, out, x0, y, width, rows, kernel, sx, sy);
            }
          }
          continue;
        }

        float delays[kTile];
        for (int y = ty * kTile; y < y_end; y++) delays[y - ty * kTile] = delay_of(y);
        BlurEdgeTile(in, smooth, out, layers_,
                     {x0, ty * kTile, width, y_end - ty * kTile, EdgeReach(tile), {tile.wide, tile.narrow, tile.front}, exposure},
                     delays, samples);
      }
    }
  });
  return true;
}

}  // namespace robot_devices
