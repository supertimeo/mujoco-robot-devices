// Champ de flou : déplacement apparent et cercle de confusion de chaque zone de l'image, calculés à partir des poses
// de deux images successives et d'une image de profondeur en basse résolution
#pragma once

#include <cstdint>
#include <vector>

#include <mujoco/mujoco.h>

#include "imaging/camera_params.h"
#include "imaging/parallel.h"

namespace robot_devices {

// Projection sténopé en pixels, origine en haut à gauche
struct Pinhole {
  double focal, cx, cy;
};

struct BlurCell {
  float vx, vy;  // vitesse apparente (px/s)
  float coc;     // rayon du cercle de confusion (px)
  float depth;   // distance le long de l'axe optique (m)
};

struct BlurField {
  int width = 0, height = 0;
  double scale = 1, offset_x = 0, offset_y = 0;  // cellule = pixel * scale + offset
  std::vector<BlurCell> cells;

  const BlurCell& At(int x, int y) const { return cells[static_cast<size_t>(y) * width + x]; }
};

class MotionTracker {
 public:
  explicit MotionTracker(int camera) : camera_(camera) {}

  // Mémorise les poses de l'image courante. pixels_per_radian et pose servent à ignorer les mouvements invisibles
  void Update(const mjModel* m, const mjData* d, const Pinhole& lens, int width, int height, double shutter_time);
  bool moving() const { return moving_; }                    // un mouvement est visible : profondeur nécessaire
  bool objects_moving() const { return !moved_.empty(); }    // des objets visibles bougent : segmentation nécessaire
  double interval() const { return interval_; }              // durée depuis l'image précédente (s)

  // Remplit le champ. segmentation peut être nul si aucun objet visible ne bouge
  void Fill(const float* depth, const uint8_t* segmentation, int width, int height, double near_plane,
            double far_plane, const Pinhole& small, const Pinhole& full, ThreadPool& pool, BlurField& field) const;

 private:
  struct Poses {
    double time = 0;
    mjtNum cam_pos[3], cam_mat[9];
    std::vector<mjtNum> geom_pos, geom_mat;
  };

  int camera_;
  int frames_ = 0;
  double interval_ = 0;
  bool moving_ = false;
  Poses current_, previous_;
  std::vector<int> moved_;  // géométries visibles qui bougent par rapport au monde
};

}  // namespace robot_devices
