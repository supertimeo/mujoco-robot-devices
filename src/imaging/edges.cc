#include "imaging/edges.h"

#include <intrin.h>

namespace robot_devices {
namespace {

constexpr float kCloser = 0.998f;  // une surface est devant une autre si sa distance est inférieure à ce rapport

// Pixels autour de la zone, lus sans contrôle de bord : adresses du premier pixel de la zone
struct Source {
  const uint8_t *sharp, *soft;
  const float *vx, *vy, *coc, *depth;
  ptrdiff_t stride;  // en pixels
};

// Copie de la zone et de son entourage avec bords prolongés, quand les lectures sortiraient de l'image
struct Patch {
  std::vector<uint8_t> sharp, soft;
  std::vector<float> planes[4];

  Source Build(const ConstImage& a, const ConstImage& b, const BlurLayers& layers, const EdgeTile& t) {
    const int width = t.width + 2 * t.reach + 8, height = t.height + 2 * t.reach;
    const size_t size = static_cast<size_t>(width) * height;
    sharp.resize(4 * size);
    soft.resize(4 * size);
    const std::vector<float>* from[4] = {&layers.vx, &layers.vy, &layers.coc, &layers.depth};
    for (auto& plane : planes) plane.resize(size);
    for (int y = 0; y < height; y++) {
      const size_t row = static_cast<size_t>(std::clamp(t.y - t.reach + y, 0, a.height - 1)) * a.width;
      for (int x = 0; x < width; x++) {
        const size_t source = row + std::clamp(t.x - t.reach + x, 0, a.width - 1);
        const size_t target = static_cast<size_t>(y) * width + x;
        std::memcpy(&sharp[4 * target], a.data + 4 * source, 4);
        std::memcpy(&soft[4 * target], b.data + 4 * source, 4);
        for (int i = 0; i < 4; i++) planes[i][target] = (*from[i])[source];
      }
    }
    const size_t origin = static_cast<size_t>(t.reach) * width + t.reach;
    return {&sharp[4 * origin], &soft[4 * origin], &planes[0][origin], &planes[1][origin],
            &planes[2][origin], &planes[3][origin], width};
  }
};

struct Cells8 {
  __m256 vx, vy, coc, depth;
};

Cells8 LoadCells(const Source& s, ptrdiff_t offset) {
  return {_mm256_loadu_ps(s.vx + offset), _mm256_loadu_ps(s.vy + offset), _mm256_loadu_ps(s.coc + offset),
          _mm256_loadu_ps(s.depth + offset)};
}

__m256 Abs(__m256 v) { return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), v); }

// Masque des points où `other` est un autre objet, situé devant `cell`
__m256 Hides(const Cells8& other, const Cells8& cell, __m256 hold) {
  const __m256 closer =
      _mm256_cmp_ps(other.depth, _mm256_mul_ps(cell.depth, _mm256_set1_ps(kCloser)), _CMP_LT_OQ);
  const __m256 speed = _mm256_add_ps(Abs(_mm256_sub_ps(other.vx, cell.vx)), Abs(_mm256_sub_ps(other.vy, cell.vy)));
  const __m256 change = _mm256_fmadd_ps(speed, hold, Abs(_mm256_sub_ps(other.coc, cell.coc)));
  return _mm256_and_ps(closer, _mm256_cmp_ps(change, _mm256_set1_ps(kSameBlur), _CMP_GT_OQ));
}

// Couleurs de 8 pixels en 16 bits : pixels 0 1 4 5 dans low, 2 3 6 7 dans high
struct Color8 {
  __m256i low, high;
};

// Lecture bilinéaire avec le même décalage pour les 8 pixels
Color8 LoadColor(const uint8_t* origin, ptrdiff_t stride, float x, float y) {
  const int ix = Floor(x), iy = Floor(y);
  const int fx = static_cast<int>((x - ix) * 64 + 0.5f), fy = static_cast<int>((y - iy) * 32767 + 0.5f);
  const uint8_t* p = origin + 4 * (iy * stride + ix);
  const auto load = [](const uint8_t* q) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q)); };
  const __m256i a = load(p), b = load(p + 4), c = load(p + 4 * stride), d = load(p + 4 * stride + 4);
  const __m256i wx = _mm256_set1_epi16(static_cast<short>((64 - fx) | fx << 8));
  const __m256i wy = _mm256_set1_epi16(static_cast<short>(fy)), round = _mm256_set1_epi16(32);
  const auto blend = [&](__m256i ab, __m256i cd) {
    const __m256i top = _mm256_maddubs_epi16(ab, wx), bottom = _mm256_maddubs_epi16(cd, wx);
    const __m256i mixed = _mm256_add_epi16(top, _mm256_mulhrs_epi16(_mm256_sub_epi16(bottom, top), wy));
    return _mm256_srli_epi16(_mm256_add_epi16(mixed, round), 6);
  };
  return {blend(_mm256_unpacklo_epi8(a, b), _mm256_unpacklo_epi8(c, d)),
          blend(_mm256_unpackhi_epi8(a, b), _mm256_unpackhi_epi8(c, d))};
}

// Sommes pondérées de 8 pixels ; poids en Q15
struct Sum8 {
  __m256i low = _mm256_setzero_si256(), high = _mm256_setzero_si256();
  void Add(const Color8& color, __m256i weight) {
    const __m256i twice = _mm256_or_si256(weight, _mm256_slli_epi32(weight, 16));
    low = _mm256_add_epi16(low, _mm256_mulhrs_epi16(color.low, _mm256_unpacklo_epi32(twice, twice)));
    high = _mm256_add_epi16(high, _mm256_mulhrs_epi16(color.high, _mm256_unpackhi_epi32(twice, twice)));
  }
  void AddMasked(const Color8& color, __m256 mask) {
    const __m256i m = _mm256_castps_si256(mask);
    low = _mm256_add_epi16(low, _mm256_and_si256(color.low, _mm256_unpacklo_epi32(m, m)));
    high = _mm256_add_epi16(high, _mm256_and_si256(color.high, _mm256_unpackhi_epi32(m, m)));
  }
  // Écrit les 8 pixels sous forme de 32 nombres
  void Store(float* out) const {
    const __m256i first = _mm256_permute2x128_si256(low, high, 0x20), second = _mm256_permute2x128_si256(low, high, 0x31);
    const auto put = [](float* p, __m128i words) { _mm256_storeu_ps(p, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(words))); };
    put(out, _mm256_castsi256_si128(first));
    put(out + 8, _mm256_extracti128_si256(first, 1));
    put(out + 16, _mm256_castsi256_si128(second));
    put(out + 24, _mm256_extracti128_si256(second, 1));
  }
};

int Nearest(float v) { return Floor(v + 0.5f); }

}  // namespace

void RefineTile(const ConstImage& image, const BlurField& field, int x0, int y0, int x1, int y1, float hold,
                BlurLayers& layers) {
  const float scale = static_cast<float>(field.scale), inverse = 1 / scale;
  const float ox = static_cast<float>(field.offset_x), oy = static_cast<float>(field.offset_y);
  const auto write = [&](size_t i, const BlurCell& c) {
    layers.vx[i] = c.vx;
    layers.vy[i] = c.vy;
    layers.coc[i] = c.coc;
    layers.depth[i] = c.depth;
  };
  const auto cell_of = [&](int p, float offset, int limit) {
    return std::clamp(static_cast<int>((p + 0.5f) * scale + offset), 0, limit - 1);
  };
  for (int y = y0; y < y1;) {
    const int v = cell_of(y, oy, field.height);
    int y_next = y + 1;
    while (y_next < y1 && cell_of(y_next, oy, field.height) == v) y_next++;
    for (int x = x0; x < x1;) {
      const int u = cell_of(x, ox, field.width);
      int x_next = x + 1;
      while (x_next < x1 && cell_of(x_next, ox, field.width) == u) x_next++;

      // Cellules voisines d'un autre objet, avec la couleur de leur centre
      struct Candidate {
        const BlurCell* cell;
        int color[3];
      } candidates[9];
      int count = 0;
      const BlurCell& center = field.At(u, v);
      for (int dv = -1; dv <= 1; dv++) {
        for (int du = -1; du <= 1; du++) {
          const int nu = u + du, nv = v + dv;
          if (nu < 0 || nv < 0 || nu >= field.width || nv >= field.height) continue;
          const BlurCell& cell = field.At(nu, nv);
          if ((du || dv) && BlurChange(cell, center, hold) <= kSameBlur) continue;
          const int px = std::clamp(static_cast<int>((nu + 0.5f - ox) * inverse), 0, image.width - 1);
          const int py = std::clamp(static_cast<int>((nv + 0.5f - oy) * inverse), 0, image.height - 1);
          const uint8_t* color = image.Row(py) + 4 * px;
          candidates[count++] = {&cell, {color[0], color[1], color[2]}};
          if (!du && !dv) std::swap(candidates[0], candidates[count - 1]);  // la cellule du pixel gagne à égalité
        }
      }
      for (int py = y; py < y_next; py++) {
        const uint8_t* row = image.Row(py);
        for (int px = x; px < x_next; px++) {
          const BlurCell* best = &center;
          if (count > 1) {
            int lowest = 1 << 30;
            for (int i = 0; i < count; i++) {
              const int r = row[4 * px] - candidates[i].color[0], g = row[4 * px + 1] - candidates[i].color[1],
                        b = row[4 * px + 2] - candidates[i].color[2];
              const int distance = r * r + g * g + b * b;
              if (distance < lowest) {
                lowest = distance;
                best = candidates[i].cell;
              }
            }
          }
          write(static_cast<size_t>(py) * image.width + px, *best);
        }
      }
      x = x_next;
    }
    y = y_next;
  }
}

void BlurEdgeTile(const ConstImage& sharp, const ConstImage& soft, const Image& out, const BlurLayers& layers,
                  const EdgeTile& t, const float* delays, int samples) {
  Source s;
  thread_local Patch patch;
  if (t.x < t.reach || t.y < t.reach || t.x + 16 + t.reach + 8 > sharp.width || t.y + t.height + t.reach > sharp.height) {
    s = patch.Build(sharp, soft, layers, t);
  } else {
    const size_t origin = static_cast<size_t>(t.y) * sharp.width + t.x;
    s = {sharp.data + 4 * origin,  soft.data + 4 * origin,    layers.vx.data() + origin,
         layers.vy.data() + origin, layers.coc.data() + origin, layers.depth.data() + origin, sharp.width};
  }

  const auto cell_at = [&](ptrdiff_t i) { return BlurCell{s.vx[i], s.vy[i], s.coc[i], s.depth[i]}; };
  const BlurCell& front = t.surfaces[2];
  // Un noyau par surface au flou distinct : chacune recouvre le fond avec son propre flou
  float longest = 0;
  for (int y = 0; y < t.height; y++) longest = std::max(longest, std::abs(delays[y]));
  Kernel own, kernels[3];
  BlurCell covers[3];
  int cover_count = 0;
  for (const BlurCell& surface : t.surfaces) {
    bool known = false;
    for (int k = 0; k < cover_count; k++) {
      known = known || BlurChange(surface, covers[k], t.exposure / 2 + longest) <= 2 * kSameBlur;
    }
    if (known) continue;
    BuildKernel(kernels[cover_count], surface.vx * t.exposure, surface.vy * t.exposure, surface.coc, samples);
    covers[cover_count++] = surface;
  }
  const __m256 half_exposure = _mm256_set1_ps(t.exposure / 2);

  for (int y = 0; y < t.height; y++) {
    const float delay = delays[y], hold_value = t.exposure / 2 + std::abs(delay);
    const auto hides = [&](const BlurCell& other, const BlurCell& cell) {
      return other.depth < cell.depth * kCloser && BlurChange(other, cell, hold_value) > kSameBlur;
    };
    const __m256 hold = _mm256_set1_ps(hold_value);
    const ptrdiff_t row = y * s.stride;
    for (int x = 0; x < t.width; x += 8) {
      // Surface présente sur chaque pixel quand la ligne est lue
      alignas(32) float vx[8], vy[8], coc[8], depth[8];
      for (int i = 0; i < 8; i++) {
        BlurCell seen = cell_at(row + x + i);
        if (delay != 0) {
          const auto moved = [&](float cvx, float cvy) {
            return cell_at((y + Nearest(-cvy * delay)) * s.stride + x + i + Nearest(-cvx * delay));
          };
          const BlurCell uncovered = moved(seen.vx, seen.vy);
          if (BlurChange(seen, uncovered, hold_value) > kSameBlur) seen = uncovered;  // l'objet a quitté ce pixel
          for (int k = 0; k < cover_count; k++) {
            const BlurCell arriving = moved(covers[k].vx, covers[k].vy);
            const float error = (std::abs(arriving.vx - covers[k].vx) + std::abs(arriving.vy - covers[k].vy)) * std::abs(delay);
            if (error < 1.5f && hides(arriving, seen)) seen = arriving;  // un objet est arrivé
          }
        }
        vx[i] = seen.vx;
        vy[i] = seen.vy;
        coc[i] = seen.coc;
        depth[i] = seen.depth;
      }
      const Cells8 here{_mm256_load_ps(vx), _mm256_load_ps(vy), _mm256_load_ps(coc), _mm256_load_ps(depth)};

      // Couleur de la surface elle-même, sans les échantillons tombés sur un objet qui la cache.
      // Les pixels au flou voisin partagent le même noyau
      Sum8 base;
      __m256 kept = _mm256_setzero_ps();
      const __m256 one = _mm256_set1_ps(1);
      for (int todo = 255; todo;) {
        unsigned long first;
        _BitScanForward(&first, todo);
        const BlurCell model{vx[first], vy[first], coc[first], depth[first]};
        const __m256 speed = _mm256_add_ps(Abs(_mm256_sub_ps(here.vx, _mm256_set1_ps(model.vx))),
                                           Abs(_mm256_sub_ps(here.vy, _mm256_set1_ps(model.vy))));
        const __m256 change = _mm256_fmadd_ps(speed, hold, Abs(_mm256_sub_ps(here.coc, _mm256_set1_ps(model.coc))));
        const __m256 group = _mm256_cmp_ps(change, _mm256_set1_ps(2 * kSameBlur), _CMP_LE_OQ);
        todo &= ~(_mm256_movemask_ps(group) | 1 << first);
        BuildKernel(own, model.vx * t.exposure, model.vy * t.exposure, model.coc, samples);
        const uint8_t* source = (model.coc > kLargeDisc ? s.soft : s.sharp) + 4 * (row + x);
        for (int i = 0; i < own.count; i++) {
          const float dx = own.x[i] - model.vx * delay, dy = own.y[i] - model.vy * delay;
          const Cells8 there = LoadCells(s, (y + Nearest(dy)) * s.stride + x + Nearest(dx));
          const __m256 use = _mm256_andnot_ps(Hides(there, here, hold), group);
          if (!_mm256_movemask_ps(use)) continue;
          base.AddMasked(LoadColor(source, s.stride, dx, dy), use);
          kept = _mm256_add_ps(kept, _mm256_and_ps(use, one));
        }
      }
      alignas(32) float color[32], count[8];
      base.Store(color);
      _mm256_store_ps(count, kept);
      for (int i = 0; i < 8; i++) {
        if (count[i] == 0) {
          // Fond entièrement caché : on prend le fond visible le plus proche dans la direction du mouvement relatif
          const BlurCell cell{vx[i], vy[i], coc[i], depth[i]};
          float ux = cell.vx - front.vx, uy = cell.vy - front.vy;
          const float length = std::max(1e-6f, std::sqrt(ux * ux + uy * uy));
          ptrdiff_t found = row + x + i;
          for (int step = 1, done = 0; step < t.reach && !done; step++) {
            for (int side : {-step, step}) {
              const ptrdiff_t at = (y + Nearest(side * uy / length)) * s.stride + x + i + Nearest(side * ux / length);
              if (hides(cell_at(at), cell)) continue;
              found = at;
              done = 1;
              break;
            }
          }
          for (int c = 0; c < 4; c++) color[4 * i + c] = s.sharp[4 * found + c];
          count[i] = 1;
        }
        const __m128 mean = _mm_div_ps(_mm_load_ps(color + 4 * i), _mm_set1_ps(count[i]));
        _mm_store_ps(color + 4 * i, mean);
      }

      // Objets plus proches dont le flou recouvre ces pixels
      Sum8 cover;
      __m256 alpha = _mm256_setzero_ps();
      for (int k = 0; k < cover_count; k++) {
      const Kernel& kernel = kernels[k];
      const uint8_t* front_source = covers[k].coc > kLargeDisc ? s.soft : s.sharp;
      const __m256 share = _mm256_set1_ps(1.0f / kernel.count);
      for (int i = 0; i < kernel.count; i++) {
        const float dx = kernel.x[i] - covers[k].vx * delay, dy = kernel.y[i] - covers[k].vy * delay;
        const Cells8 there = LoadCells(s, (y + Nearest(dy)) * s.stride + x + Nearest(dx));
        __m256 hiding = Hides(there, here, hold);
        if (!_mm256_movemask_ps(hiding)) continue;
        // Chaque échantillon ne compte que pour le noyau le plus proche de son propre flou
        const auto gap = [&](const BlurCell& c) {
          const __m256 speed = _mm256_add_ps(Abs(_mm256_sub_ps(there.vx, _mm256_set1_ps(c.vx))),
                                             Abs(_mm256_sub_ps(there.vy, _mm256_set1_ps(c.vy))));
          return _mm256_fmadd_ps(speed, hold, Abs(_mm256_sub_ps(there.coc, _mm256_set1_ps(c.coc))));
        };
        const __m256 mine = gap(covers[k]);
        for (int other = 0; other < cover_count; other++) {
          if (other < k) hiding = _mm256_and_ps(hiding, _mm256_cmp_ps(mine, gap(covers[other]), _CMP_LT_OQ));
          if (other > k) hiding = _mm256_and_ps(hiding, _mm256_cmp_ps(mine, gap(covers[other]), _CMP_LE_OQ));
        }
        if (!_mm256_movemask_ps(hiding)) continue;
        // Position du pixel dans le noyau de l'objet, le long de l'écart
        const __m256 late = _mm256_set1_ps(delay);
        const __m256 px = _mm256_fmadd_ps(there.vx, late, _mm256_set1_ps(dx));
        const __m256 py = _mm256_fmadd_ps(there.vy, late, _mm256_set1_ps(dy));
        const __m256 distance = _mm256_sqrt_ps(
            _mm256_fmadd_ps(px, px, _mm256_fmadd_ps(py, py, _mm256_set1_ps(1e-6f))));
        const __m256 along = Abs(_mm256_fmadd_ps(there.vx, px, _mm256_mul_ps(there.vy, py)));
        const __m256 extent = _mm256_fmadd_ps(_mm256_div_ps(along, distance), half_exposure, there.coc);
        __m256 weight = _mm256_add_ps(_mm256_sub_ps(extent, distance), one);
        weight = _mm256_and_ps(hiding, _mm256_min_ps(_mm256_max_ps(weight, _mm256_setzero_ps()), one));
        if (_mm256_testz_ps(_mm256_cmp_ps(weight, _mm256_setzero_ps(), _CMP_GT_OQ),
                            _mm256_castsi256_ps(_mm256_set1_epi32(-1)))) {
          continue;
        }
        Color8 tap = LoadColor(front_source + 4 * (row + x), s.stride, dx, dy);
        // Couleurs multipliées par 64 pour garder la précision malgré le petit poids de chaque échantillon
        tap.low = _mm256_slli_epi16(tap.low, 6);
        tap.high = _mm256_slli_epi16(tap.high, 6);
        weight = _mm256_mul_ps(weight, share);
        weight = _mm256_min_ps(weight, _mm256_sub_ps(one, alpha));  // jamais plus que toute la lumière
        cover.Add(tap, _mm256_cvtps_epi32(_mm256_mul_ps(weight, _mm256_set1_ps(32767))));
        alpha = _mm256_add_ps(alpha, weight);
      }
      }
      alignas(32) float over[32], covered[8];
      cover.Store(over);
      _mm256_store_ps(covered, alpha);
      uint8_t* target = out.Row(t.y + y) + 4 * static_cast<size_t>(t.x + x);
      for (int i = 0; i < std::min(8, t.width - x); i++) {
        Store(target + 4 * i, _mm_fmadd_ps(_mm_load_ps(over + 4 * i), _mm_set1_ps(1 / 64.0f),
                                           _mm_mul_ps(_mm_load_ps(color + 4 * i), _mm_set1_ps(1 - covered[i]))));
      }
    }
  }
}

}  // namespace robot_devices
