// Flou de mise au point, flou de mouvement et obturateur déroulant, appliqués en une seule passe
#pragma once

#include <vector>

#include "imaging/edges.h"
#include "imaging/image.h"
#include "imaging/motion.h"

namespace robot_devices {

struct Shutter {
  double exposure;  // temps de pose (s)
  double rolling;   // durée de lecture de l'image (s)
};

class BlurPass {
 public:
  // Renvoie faux, sans rien écrire, si aucun flou n'est visible
  bool Apply(const ConstImage& in, const Image& out, const BlurField& field, const Shutter& shutter, int samples,
             ThreadPool& pool);

 private:
  struct Tile {
    // Surfaces au flou le plus étendu, le moins étendu, et surface la plus proche
    BlurCell wide, narrow, front;
    float jump;          // plus grande rupture du flou entre points voisins (px)
    float reach, least;  // étendues maximale et minimale du flou (px)
    void Merge(const Tile& other);
  };

  static int EdgeReach(const Tile& tile);
  void BuildTiles(const ConstImage& in, const BlurField& field, const Shutter& shutter, ThreadPool& pool);

  int columns_ = 0, rows_ = 0;
  float largest_ = 0, largest_disc_ = 0;
  std::vector<Tile> tiles_, spread_;
  std::vector<uint8_t> refine_;  // zones où le champ est recalé sur l'image
  BlurLayers layers_;
  std::vector<uint8_t> soft_;  // image légèrement lissée, pour les grands flous peu échantillonnés
};

}  // namespace robot_devices
