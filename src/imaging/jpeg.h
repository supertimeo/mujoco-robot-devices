// Défauts de la compression JPEG (4:2:0) : quantification des blocs 8x8, sans produire de fichier
#pragma once

#include <cstdint>
#include <vector>

#include "imaging/parallel.h"

namespace robot_devices {

class JpegPass {
 public:
  void Apply(uint8_t* image, int width, int height, int channels, bool bgr, int quality, ThreadPool& pool);

 private:
  std::vector<float> luma_, blue_, red_;
};

}  // namespace robot_devices
