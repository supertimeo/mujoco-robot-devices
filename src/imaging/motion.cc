#include "imaging/motion.h"

#include <algorithm>
#include <cmath>

namespace robot_devices {
namespace {

constexpr double kInvisibleMotion = 0.1;  // déplacement négligé (px)
constexpr double kNearestObject = 0.05;   // distance minimale supposée pour borner l'effet d'une translation (m)

// Transformation affine en simple précision
struct Affine {
  float m[12];
};

double RotationAngle(const mjtNum* a, const mjtNum* b) {
  double trace = 0;
  for (int i = 0; i < 9; i++) trace += a[i] * b[i];
  return std::acos(std::clamp((trace - 1) / 2, -1.0, 1.0));
}

// Point du repère caméra actuel -> position, dans le repère caméra précédent, du même point de l'objet.
// L'objet est passé de (pos_a, mat_a) à (pos_b, mat_b) ; nul pour le décor fixe
Affine Reprojection(const mjtNum* cam_pos_a, const mjtNum* cam_mat_a, const mjtNum* cam_pos_b, const mjtNum* cam_mat_b,
                    const mjtNum* pos_a, const mjtNum* mat_a, const mjtNum* pos_b, const mjtNum* mat_b) {
  mjtNum rotation[9], origin[3];
  if (pos_a) {
    mjtNum turn[9], arm[3];
    mju_mulMatMatT(turn, mat_a, mat_b, 3, 3, 3);
    mju_mulMatMat(rotation, turn, cam_mat_b, 3, 3, 3);
    mju_sub3(arm, cam_pos_b, pos_b);
    mju_mulMatVec3(origin, turn, arm);
    mju_addTo3(origin, pos_a);
  } else {
    mju_copy(rotation, cam_mat_b, 9);
    mju_copy3(origin, cam_pos_b);
  }
  mju_subFrom3(origin, cam_pos_a);
  mjtNum linear[9], shift[3];
  mju_mulMatTMat(linear, cam_mat_a, rotation, 3, 3, 3);
  mju_mulMatTVec3(shift, cam_mat_a, origin);
  Affine out;
  for (int r = 0; r < 3; r++) {
    for (int c = 0; c < 3; c++) out.m[4 * r + c] = static_cast<float>(linear[3 * r + c]);
    out.m[4 * r + 3] = static_cast<float>(shift[r]);
  }
  return out;
}

}  // namespace

void MotionTracker::Update(const mjModel* m, const mjData* d, const Pinhole& lens, int width, int height,
                           double shutter_time) {
  // Même instant rendu deux fois : on garde la même référence, donc le même flou
  if (frames_ == 0 || d->time != current_.time) {
    std::swap(previous_, current_);
    current_.time = d->time;
    frames_ = std::min(frames_ + 1, 2);
    if (frames_ == 2 && current_.time < previous_.time) frames_ = 1;  // retour en arrière : simulation relancée
  }
  mju_copy3(current_.cam_pos, d->cam_xpos + 3 * camera_);
  mju_copy(current_.cam_mat, d->cam_xmat + 9 * camera_, 9);
  current_.geom_pos.assign(d->geom_xpos, d->geom_xpos + 3 * m->ngeom);
  current_.geom_mat.assign(d->geom_xmat, d->geom_xmat + 9 * m->ngeom);

  moved_.clear();
  moving_ = false;
  interval_ = frames_ == 2 ? current_.time - previous_.time : 0;
  if (interval_ <= 0 || shutter_time <= 0) return;

  // Borne du déplacement en pixels pendant la pose
  const double pixels = lens.focal * shutter_time / interval_;
  const auto visible = [&](const mjtNum* pos_a, const mjtNum* mat_a, const mjtNum* pos_b, const mjtNum* mat_b,
                           double radius) {
    const double travel = mju_dist3(pos_a, pos_b), turn = RotationAngle(mat_a, mat_b);
    return pixels * (travel + turn * radius) / kNearestObject > kInvisibleMotion;
  };
  moving_ = visible(previous_.cam_pos, previous_.cam_mat, current_.cam_pos, current_.cam_mat, 1.0);

  const double half_diagonal = std::hypot(width, height) / 2 / lens.focal;
  const double slope = std::hypot(1.0, half_diagonal);
  for (int g = 0; g < m->ngeom; g++) {
    const mjtNum* pos = &current_.geom_pos[3 * g];
    const double radius = m->geom_rbound[g];
    if (!visible(&previous_.geom_pos[3 * g], &previous_.geom_mat[9 * g], pos, &current_.geom_mat[9 * g],
                 radius > 0 ? radius : 10)) {
      continue;
    }
    if (radius > 0) {  // un plan (rayon nul) est toujours considéré comme visible
      mjtNum relative[3], local[3];
      mju_sub3(relative, pos, current_.cam_pos);
      mju_mulMatTVec3(local, current_.cam_mat, relative);
      const double ahead = -local[2], side = std::hypot(local[0], local[1]);
      // Sphère englobante hors du cône de vision
      if (ahead < -radius || side - ahead * half_diagonal > radius * slope) continue;
    }
    moved_.push_back(g);
  }
  moving_ = moving_ || !moved_.empty();
}

void MotionTracker::Fill(const float* depth, const uint8_t* segmentation, int width, int height, double near_plane,
                         double far_plane, const Pinhole& small, const Pinhole& full, ThreadPool& pool,
                         BlurField& field) const {
  field.width = width;
  field.height = height;
  field.scale = small.focal / full.focal;
  field.offset_x = small.cx - full.cx * field.scale;
  field.offset_y = small.cy - full.cy * field.scale;
  field.cells.resize(static_cast<size_t>(width) * height);

  // Une transformation par objet mobile ; l'indice 0 est le décor fixe
  std::vector<Affine> motions;
  std::vector<int> motion_of_geom(current_.geom_pos.size() / 3 + 1, 0);
  if (moving_) {
    const Poses &a = previous_, &b = current_;
    motions.push_back(
        Reprojection(a.cam_pos, a.cam_mat, b.cam_pos, b.cam_mat, nullptr, nullptr, nullptr, nullptr));
    for (int g : moved_) {
      motion_of_geom[g + 1] = static_cast<int>(motions.size());
      motions.push_back(Reprojection(a.cam_pos, a.cam_mat, b.cam_pos, b.cam_mat, &a.geom_pos[3 * g],
                                     &a.geom_mat[9 * g], &b.geom_pos[3 * g], &b.geom_mat[9 * g]));
    }
  }

  const float product = static_cast<float>(near_plane * far_plane), near_f = static_cast<float>(near_plane);
  const float span = static_cast<float>(far_plane - near_plane), rate = static_cast<float>(1 / std::max(interval_, 1e-9));
  const float inverse_focal = static_cast<float>(1 / small.focal), focal = static_cast<float>(full.focal);
  pool.For(height, 16, [&](int begin, int end) {
    for (int y = begin; y < end; y++) {
      const float ray_y = -(y + 0.5f - static_cast<float>(small.cy)) * inverse_focal;
      for (int x = 0; x < width; x++) {
        const size_t i = static_cast<size_t>(y) * width + x;
        BlurCell& cell = field.cells[i];
        const float z = product / (near_f + depth[i] * span);  // profondeur inversée, 0 à l'infini
        cell = {0, 0, 0, z};
        if (!moving_) continue;
        int motion = 0;
        if (segmentation) {
          const uint8_t* id = segmentation + 4 * i;
          const size_t index = id[0] | id[1] << 8 | id[2] << 16;
          if (index < motion_of_geom.size()) motion = motion_of_geom[index];
        }
        const float* t = motions[motion].m;
        const float ray_x = (x + 0.5f - static_cast<float>(small.cx)) * inverse_focal;
        const float px = ray_x * z, py = ray_y * z;
        const float qx = t[0] * px + t[1] * py - t[2] * z + t[3];
        const float qy = t[4] * px + t[5] * py - t[6] * z + t[7];
        const float qz = -(t[8] * px + t[9] * py - t[10] * z + t[11]);
        if (qz < 1e-3f) continue;
        cell.vx = (ray_x - qx / qz) * focal * rate;
        cell.vy = (qy / qz - ray_y) * focal * rate;
      }
    }
  });
}

}  // namespace robot_devices
