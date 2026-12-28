#include "imaging/blur_kernel.h"

#include <numeric>

namespace robot_devices {
namespace {

// Points répartis dans un segment et un disque unités, pour chaque nombre d'échantillons
struct UnitKernels {
  float along[kMaxTaps + 1][kMaxTaps], x[kMaxTaps + 1][kMaxTaps], y[kMaxTaps + 1][kMaxTaps];

  UnitKernels() {
    for (int n = 1; n <= kMaxTaps; n++) {
      // Pas premier avec n : mélange l'ordre des points du disque le long du segment
      int stride = std::max(1, static_cast<int>(n * 0.618f));
      while (std::gcd(stride, n) != 1) stride++;
      for (int i = 0; i < n; i++) {
        const int j = i * stride % n;
        const float radius = std::sqrt((j + 0.5f) / n), angle = j * 2.39996323f;  // spirale d'angle doré
        along[n][i] = (i + 0.5f) / n - 0.5f;
        x[n][i] = radius * std::cos(angle);
        y[n][i] = radius * std::sin(angle);
      }
    }
  }
};

int TapCount(float line, float disc, int samples) {
  // Un échantillon bilinéaire couvre environ 1,5 px sur un segment et 2 px² sur un disque
  const float needed = line / 1.5f + 2 + 1.57f * disc * disc;
  const int limit = disc > 1 ? 2 * samples : samples;
  return std::clamp(static_cast<int>(needed), disc > 0.25f ? 6 : 2, std::max(std::min(limit, kMaxTaps), 6));
}

}  // namespace

void BuildKernel(Kernel& kernel, float line_x, float line_y, float disc, int samples) {
  static const UnitKernels unit;
  const int n = kernel.count = TapCount(std::sqrt(line_x * line_x + line_y * line_y), disc, samples);
  for (int i = 0; i < n; i++) {
    kernel.x[i] = unit.along[n][i] * line_x + unit.x[n][i] * disc;
    kernel.y[i] = unit.along[n][i] * line_y + unit.y[n][i] * disc;
  }
}

}  // namespace robot_devices
