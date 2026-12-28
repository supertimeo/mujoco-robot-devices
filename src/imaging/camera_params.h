// Réglages d'une caméra réaliste, lus dans les attributs <config> du plugin robot_devices.camera
#pragma once

#include <array>
#include <cstdint>

#include <mujoco/mujoco.h>

#include "common/config.h"

namespace robot_devices {

struct CameraParams {
  // Optique
  double sensor_height;                // hauteur du capteur (m) : fixe la focale réelle, donc le flou de mise au point
  double f_number;                     // ouverture (0 : tout est net)
  double focus_distance;               // distance de netteté (m)
  bool autofocus;                      // mise au point automatique sur le centre de l'image
  double autofocus_time;               // temps de réponse de la mise au point (s)
  double lens_blur;                    // flou fixe de l'objectif, écart-type (px)
  std::array<double, 5> distortion;    // k1 k2 p1 p2 k3, convention OpenCV
  double chromatic_aberration;         // écart de grandissement du rouge et du bleu
  double vignetting;                   // perte de lumière dans les coins (0 à 1)
  // Mouvement
  double exposure_time;                // temps de pose (s)
  bool accumulate;                     // moyenne de plusieurs rendus au lieu du flou calculé
  int motion_samples;                  // échantillons du flou, ou nombre de rendus en mode accumulate
  double rolling_shutter;              // durée de lecture de l'image, de la première à la dernière ligne (s)
  // Capteur
  double full_well;                    // électrons d'un pixel blanc (0 : aucun bruit)
  double read_noise;                   // bruit de lecture (électrons)
  double fixed_noise;                  // écart relatif de sensibilité entre pixels
  double dead_pixels;                  // proportion de pixels morts
  bool bayer;                          // matrice de couleurs RGGB et dématriçage
  // Électronique
  double brightness, gain;             // luminosité de l'image ; part obtenue par amplification (plus de bruit)
  bool auto_exposure;
  double ae_target, ae_time, ae_max_gain;
  std::array<double, 3> white_balance;
  double gamma, sharpness;
  int jpeg_quality;                    // 0 : pas de compression
  bool bgr;                            // ordre des couleurs de sortie : bleu, vert, rouge (OpenCV)
  int threads;
  uint64_t seed;

  static CameraParams Parse(Config& config, const mjModel* m, int instance);

  bool Distorts() const;
  bool HasMotion() const { return exposure_time > 0 || rolling_shutter > 0; }
  // Vrai si le développement ligne à ligne modifie l'image
  bool Develops() const;
};

// Instance du plugin rattachée à une caméra (-1 si absente)
int FindCameraInstance(const mjModel* m, int camera);

inline constexpr const char* kCameraPlugin = "robot_devices.camera";

}  // namespace robot_devices
