// Flou au bord entre deux objets qui n'ont pas le même flou : le premier plan se mélange au fond, jamais l'inverse
#pragma once

#include <cmath>
#include <vector>

#include "imaging/blur_kernel.h"
#include "imaging/image.h"
#include "imaging/motion.h"

namespace robot_devices {

// Champ de flou pixel par pixel, rempli seulement autour des ruptures
struct BlurLayers {
  std::vector<float> vx, vy, coc, depth;
  void Resize(size_t size) {
    for (std::vector<float>* layer : {&vx, &vy, &coc, &depth}) layer->resize(size);
  }
};

// Écart de flou au-delà duquel deux points appartiennent à des objets traités séparément (px)
inline constexpr float kSameBlur = 0.25f;

inline float BlurChange(const BlurCell& a, const BlurCell& b, float hold) {
  return (std::abs(a.vx - b.vx) + std::abs(a.vy - b.vy)) * hold + std::abs(a.coc - b.coc);
}

// Remplit les couches d'une zone. Près d'un bord, chaque pixel prend le flou de la cellule voisine dont la couleur
// ressemble le plus à la sienne : le contour suit l'image en pleine résolution et non le champ basse résolution
void RefineTile(const ConstImage& image, const BlurField& field, int x0, int y0, int x1, int y1, float hold,
                BlurLayers& layers);

struct EdgeTile {
  int x, y, width, height;  // zone à calculer (16x16 au plus)
  int reach;                // distance maximale des lectures autour de la zone (px)
  BlurCell surfaces[3];     // surfaces présentes dans l'entourage ; la dernière est la plus proche
  float exposure;           // temps de pose (s)
};

// delays : instant de lecture de chaque ligne de la zone (s). soft : image lissée pour les grands disques
void BlurEdgeTile(const ConstImage& sharp, const ConstImage& soft, const Image& out, const BlurLayers& layers,
                  const EdgeTile& tile, const float* delays, int samples);

}  // namespace robot_devices
