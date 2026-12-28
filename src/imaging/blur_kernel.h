// Noyau de flou : un segment (mouvement) élargi en disque (mise au point)
#pragma once

#include <algorithm>
#include <cmath>

namespace robot_devices {

inline constexpr int kMaxTaps = 128;
inline constexpr float kLargeDisc = 1.8f;  // rayon à partir duquel on échantillonne l'image lissée (px)

struct Kernel {
  int count = 0;  // au moins 2
  float x[kMaxTaps], y[kMaxTaps];
};

void BuildKernel(Kernel& kernel, float line_x, float line_y, float disc, int samples);

// Partie entière inférieure, sans appel de fonction
inline int Floor(float v) {
  const int i = static_cast<int>(v);
  return i - (v < i);
}

}  // namespace robot_devices
