// Distorsion de l'objectif (modèle d'OpenCV) et aberration chromatique
#pragma once

#include <array>
#include <vector>

#include "imaging/image.h"
#include "imaging/motion.h"

namespace robot_devices {

class LensWarp {
 public:
  // output : projection de l'image finale. Le rendu est `overscan` fois plus large, de même focale en pixels
  LensWarp(const Pinhole& output, int width, int height, const std::array<double, 5>& distortion, double aberration);

  double overscan() const { return overscan_; }
  bool valid() const { return valid_; }  // faux si la distorsion n'est pas inversible dans l'image
  void Apply(const ConstImage& in, const Image& out, ThreadPool& pool) const;

 private:
  Pinhole lens_;
  int width_, height_, columns_, rows_;
  double aberration_, overscan_ = 1;
  bool valid_ = true;
  std::vector<float> grid_;  // rayon sans distorsion (x, y) tous les kStep pixels
};

}  // namespace robot_devices
