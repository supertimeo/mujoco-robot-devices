// Couplage entre un moteur raide et MuJoCo.
//
// Un servo ou un pas à pas oscille aussi vite que le pas de simulation (2 ms) : figer son couple pendant un pas le
// rend instable. On simule donc l'arbre seul en sous-pas, avec l'inertie et la charge vues par l'actionneur, puis on
// applique le couple qui amène MuJoCo à la même position en fin de pas. L'écart entre la vitesse prévue et la vitesse
// obtenue donne la charge extérieure pour le pas suivant.
#pragma once

#include <algorithm>
#include <cmath>

#include <mujoco/mujoco.h>

namespace robot_devices {

class Shaft {
 public:
  // État : validité, charge extérieure, vitesse interne, vitesse attendue de MuJoCo
  static constexpr int kStateSize = 4;

  // Lit l'état courant de l'actionneur
  void Read(const mjModel* m, mjData* d, int output, const mjtNum* state) {
    timestep_ = m->opt.timestep;
    position = d->actuator_length[output];
    velocity = d->actuator_velocity[output];

    // Inertie vue par l'actionneur : 1 / (J M^-1 J^T)
    const int nv = static_cast<int>(m->nv);
    mj_markStack(d);
    mjtNum* row = mj_stackAllocNum(d, nv);
    mjtNum* solved = mj_stackAllocNum(d, nv);
    mju_zero(row, nv);
    const int start = d->moment_rowadr[output];
    for (int k = start; k < start + d->moment_rownnz[output]; k++) row[d->moment_colind[k]] = d->actuator_moment[k];
    mj_solveM(m, d, solved, row, 1);
    inertia = 1 / std::max<double>(mjMINVAL, mju_dot(row, solved, nv));
    mj_freeStack(d);

    load_ = 0;
    inner_velocity_ = velocity;
    if (state[0] > 0) {
      const double surprise = velocity - state[3];
      load_ = state[1] + inertia * surprise / timestep_;
      inner_velocity_ = state[2] + surprise;
    }
  }

  // Simule l'arbre pendant un pas et renvoie le couple à appliquer.
  // torque(position, vitesse, avancement dans le pas de 0 à 1, durée du sous-pas) -> couple
  template <class Torque>
  double Drive(int substeps, Torque&& torque) {
    const double h = timestep_ / substeps;
    double q = position;
    for (int i = 0; i < substeps; i++) {
      inner_velocity_ += h * (torque(q, inner_velocity_, (i + 1.0) / substeps, h) + load_) / inertia;
      q += h * inner_velocity_;
    }
    expected_velocity_ = (q - position) / timestep_;
    return inertia * (expected_velocity_ - velocity) / timestep_ - load_;
  }

  // À appeler dans advance : `applied` est le couple réellement appliqué, après l'éventuelle limite forcerange
  void Save(double applied, mjtNum* state) const {
    const double reached = velocity + timestep_ * (applied + load_) / inertia;
    state[0] = 1;
    state[1] = load_;
    state[2] = inner_velocity_ + reached - expected_velocity_;
    state[3] = reached;
  }

  double position = 0, velocity = 0, inertia = 1;

 private:
  double timestep_ = 0, load_ = 0, inner_velocity_ = 0, expected_velocity_ = 0;
};

}  // namespace robot_devices
