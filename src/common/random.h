// Hasard sans état : chaque tirage ne dépend que de la graine et de compteurs.
// Un même état de simulation redonne donc toujours exactement les mêmes mesures.
#pragma once

#include <cmath>
#include <cstdint>

namespace robot_devices {

inline uint64_t Mix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

class Random {
 public:
  Random(uint64_t seed, uint64_t sample, uint64_t item) : state_(Mix(Mix(Mix(seed) ^ sample) ^ item)) {}

  // Uniforme dans ]0, 1[
  double Uniform() {
    state_ = Mix(state_);
    return (static_cast<double>(state_ >> 12) + 0.5) * 0x1.0p-52;
  }

  double Gaussian() { return std::sqrt(-2.0 * std::log(Uniform())) * std::cos(6.283185307179586 * Uniform()); }

 private:
  uint64_t state_;
};

// Écart de fabrication d'un appareil, dans [-1, 1] : fixe pour une graine donnée, et plus souvent petit que grand
inline double ManufacturingError(uint64_t seed, uint64_t item) {
  Random random(seed, ~0ull, item);
  double value;
  do value = random.Gaussian() / 2;
  while (std::abs(value) > 1);
  return value;
}

}  // namespace robot_devices
