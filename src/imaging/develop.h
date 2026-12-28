// Développement de l'image, ligne par ligne : flou d'objectif, vignettage, capteur (bruit, Bayer) et électronique
#pragma once

#include <cstdint>
#include <vector>

#include "imaging/camera_params.h"
#include "imaging/image.h"
#include "imaging/parallel.h"

namespace robot_devices {

class Developer {
 public:
  Developer(const CameraParams& params, int width, int height);

  // exposure : facteur de l'exposition automatique ; frame : numéro d'image, pour le bruit.
  // Renvoie la luminosité moyenne de l'image produite (0 à 1)
  double Apply(const ConstImage& in, uint8_t* out, int channels, double exposure, uint64_t frame,
               ThreadPool& pool) const;

 private:
  struct Rows;
  friend struct Rows;

  CameraParams p_;
  int width_, height_;
  std::vector<float> kernel_;       // moitié droite du noyau gaussien, centre compris
  std::vector<float> gamma_;        // table de la courbe de sortie
  std::vector<int8_t> noise_;       // tirages gaussiens précalculés
  float noise_scale_;               // écart-type 1 = valeur de la table * noise_scale_
  struct DeadPixel {
    int x;
    float value[3];
  };
  std::vector<std::vector<DeadPixel>> dead_;
};

// Copie l'image en RGBA ou RGB sans autre modification
void CopyImage(const ConstImage& in, uint8_t* out, int channels, bool bgr, ThreadPool& pool);

}  // namespace robot_devices
