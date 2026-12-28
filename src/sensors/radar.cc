// Radar (ou télémètre à ultrasons) : cibles, carte distance-vitesse ou distance la plus courte.
//
// Repère du site : X vers l'avant, Y à gauche, Z vers le haut. Azimut positif vers la gauche.
// La vitesse radiale est positive quand la cible s'éloigne.
#include <algorithm>
#include <cmath>
#include <map>
#include <tuple>
#include <vector>

#include "common/device.h"
#include "common/random.h"

namespace robot_devices {
namespace {

constexpr const char* kAttributes[] = {
    "output", "fov", "rays", "rate", "range_min", "range_max", "range_resolution", "velocity_max",
    "velocity_resolution", "angle_resolution", "range_noise", "velocity_noise", "angle_noise", "bias_abs", "bias_rel", "snr_ref",
    "specular_exponent", "max_incidence", "threshold", "max_targets", "min_velocity", "geom_groups", "seed"};

constexpr double kDeg = mjPI / 180;
constexpr int kTargetSize = 5;  // distance, azimut, élévation, vitesse radiale, rapport signal/bruit

class Radar {
 public:
  static constexpr const char* kName = "robot_devices.radar";

  struct Params {
    enum Output { kTargets, kRangeDoppler, kNearest } output;
    double fov[2];
    int rays[2];
    double rate, range_min, range_max, range_resolution, velocity_max, velocity_resolution, angle_resolution;
    double range_noise, velocity_noise, angle_noise, bias_abs, bias_rel;
    double snr_ref, specular_exponent, min_cosine, threshold, min_velocity;
    int max_targets;
    mjtByte groups[mjNGROUP];
    uint64_t seed;

    int range_bins() const { return std::max(1, static_cast<int>(std::ceil(range_max / range_resolution - 1e-9))); }
    int velocity_bins() const {
      return std::max(1, static_cast<int>(std::round(2 * velocity_max / velocity_resolution)));
    }

    static Params Parse(Config& c, const mjModel* m, int instance) {
      Params p;
      p.output = static_cast<Output>(c.Choice("output", kTargets, {"targets", "range_doppler", "nearest"}));
      const auto fov = c.Numbers("fov", {60, 20}, 0.1, 178);
      const auto rays = c.Numbers("rays", {41, 15}, 1, 1000);
      for (int i = 0; i < 2; i++) {
        p.fov[i] = fov[i] * kDeg;
        p.rays[i] = static_cast<int>(rays[i]);
      }
      p.rate = c.Number("rate", 20, 1e-3, 1e5);
      p.range_min = c.Number("range_min", 0.1, 0, 1e5);
      p.range_max = c.Number("range_max", 10, 1e-3, 1e5);
      p.range_resolution = c.Number("range_resolution", 0.05, 1e-4, 1e4);
      p.velocity_max = c.Number("velocity_max", 5, 1e-3, 1e4);
      p.velocity_resolution = c.Number("velocity_resolution", 0.1, 1e-4, 1e4);
      p.angle_resolution = c.Number("angle_resolution", 15, 0.1, 180) * kDeg;
      p.range_noise = c.Number("range_noise", 0, 0, 100);
      p.velocity_noise = c.Number("velocity_noise", 0, 0, 100);
      p.angle_noise = c.Number("angle_noise", 0, 0, 90) * kDeg;
      p.bias_abs = c.Number("bias_abs", 0, 0, 100);
      p.bias_rel = c.Number("bias_rel", 0, 0, 0.9);
      p.snr_ref = c.Number("snr_ref", 40, -100, 200);
      p.specular_exponent = c.Number("specular_exponent", 2, 0, 1000);
      p.min_cosine = std::cos(c.Number("max_incidence", 90, 0, 90) * kDeg);
      p.threshold = c.Number("threshold", 10, -100, 200);
      p.max_targets = c.Integer("max_targets", 8, 1, 1024);
      p.min_velocity = c.Number("min_velocity", 0, 0, 1e4);
      const auto groups = c.Numbers("geom_groups", std::vector<double>(mjNGROUP, 1), 0, 1);
      for (int i = 0; i < mjNGROUP; i++) p.groups[i] = groups[i] > 0.5;
      p.seed = static_cast<uint64_t>(c.Integer("seed", 0, 0, 2147483647));

      if (p.range_max <= p.range_min) c.Fail("'range_max' must be greater than 'range_min'");
      if (p.output == kRangeDoppler && p.range_max / p.range_resolution * 2 * p.velocity_max / p.velocity_resolution > 1e7)
        c.Fail("the range-velocity map is too large, increase the resolutions");
      const int sensor = FindSensor(m, instance);
      if (sensor >= 0 && m->sensor_objtype[sensor] != mjOBJ_SITE) c.Fail("the sensor must be attached to a site");
      return p;
    }
  };

  static int StateSize(const Params&) { return 1; }  // indice de la dernière mesure
  static int SensorSize(const Params& p) {
    if (p.output == Params::kNearest) return 1;
    if (p.output == Params::kRangeDoppler) return p.range_bins() * p.velocity_bins();
    return 1 + kTargetSize * p.max_targets;
  }

  Radar(const Params& p, const mjModel* m, int instance) : p_(p) {
    p_.seed = ElementSeed(m, mjOBJ_SENSOR, FindSensor(m, instance), p.seed);
    p_.bias_abs *= ManufacturingError(p_.seed, 0);
    p_.bias_rel *= ManufacturingError(p_.seed, 1);

    // Grille de directions dans le faisceau elliptique, pondérée par le gain d'antenne aller-retour
    const double step_h = p.fov[0] / p.rays[0], step_v = p.fov[1] / p.rays[1];
    for (int v = 0; v < p.rays[1]; v++) {
      for (int h = 0; h < p.rays[0]; h++) {
        const double azimuth = (h + 0.5) * step_h - p.fov[0] / 2;
        const double elevation = (v + 0.5) * step_v - p.fov[1] / 2;
        const double offset = mju_pow(2 * azimuth / p.fov[0], 2) + mju_pow(2 * elevation / p.fov[1], 2);
        if (offset > 1) continue;
        directions_.push_back(std::cos(elevation) * std::cos(azimuth));
        directions_.push_back(std::cos(elevation) * std::sin(azimuth));
        directions_.push_back(std::sin(elevation));
        // Faisceau gaussien : -3 dB au bord à l'aller, donc -6 dB aller-retour
        weights_.push_back(std::pow(10, -0.6 * offset) * step_h * step_v * std::cos(elevation));
      }
    }
  }

  void Reset(const mjModel*, mjtNum* state) { state[0] = pending_ = -1; }

  void Compute(const mjModel* m, mjData* d, int instance, int) {
    const int sensor = FindSensor(m, instance);
    if (sensor < 0) return;
    pending_ = SampleIndex(d->time, p_.rate, m->opt.timestep);
    if (pending_ <= State(m, d, instance)[0]) return;  // valeur précédente conservée

    mjtNum* output = d->sensordata + m->sensor_adr[sensor];
    mju_zero(output, m->sensor_dim[sensor]);
    CastRays(m, d, m->sensor_objid[sensor]);
    const uint64_t sample = static_cast<uint64_t>(pending_);
    switch (p_.output) {
      case Params::kTargets: return WriteTargets(sample, output);
      case Params::kRangeDoppler: return WriteRangeDoppler(sample, output);
      case Params::kNearest: return WriteNearest(sample, output);
    }
  }

  void Advance(const mjModel* m, mjData* d, int instance) { State(m, d, instance)[0] = pending_; }

 private:
  struct Echo {
    double range, azimuth, elevation, velocity, power;
  };

  void CastRays(const mjModel* m, mjData* d, int site) {
    const int nray = static_cast<int>(weights_.size());
    rays_.resize(3 * nray);
    normals_.resize(3 * nray);
    distances_.resize(nray);
    geoms_.resize(nray);
    const mjtNum* origin = d->site_xpos + 3 * site;
    const mjtNum* rotation = d->site_xmat + 9 * site;
    for (int i = 0; i < nray; i++) mju_mulMatVec3(&rays_[3 * i], rotation, &directions_[3 * i]);
    mj_multiRay(m, d, origin, rays_.data(), p_.groups, 1, ExcludedBody(m, site), geoms_.data(), distances_.data(),
                normals_.data(), nray, p_.range_max);

    mjtNum sensor_velocity[6];
    mj_objectVelocity(m, d, mjOBJ_SITE, site, sensor_velocity, 0);
    const double reference = std::pow(10, p_.snr_ref / 10);

    echoes_.clear();
    for (int i = 0; i < nray; i++) {
      const double range = distances_[i];
      if (geoms_[i] < 0 || range < p_.range_min || range > p_.range_max) continue;
      const mjtNum* ray = &rays_[3 * i];
      const double cosine = std::abs(mju_dot3(&normals_[3 * i], ray));
      if (cosine < p_.min_cosine) continue;

      // Vitesse du point touché : v = v_centre + w x r (mj_objectVelocity renvoie rotation puis translation)
      mjtNum velocity[6], arm[3], tangential[3], relative[3];
      mj_objectVelocity(m, d, mjOBJ_GEOM, geoms_[i], velocity, 0);
      for (int k = 0; k < 3; k++) arm[k] = origin[k] + range * ray[k] - d->geom_xpos[3 * geoms_[i] + k];
      mju_cross(tangential, velocity, arm);
      for (int k = 0; k < 3; k++) relative[k] = velocity[3 + k] + tangential[k] - sensor_velocity[3 + k];

      // Équation radar : surface éclairée (r² dΩ) sur 1/r⁴ ; snr_ref vaut pour 1 m² de face à 1 m
      const mjtNum* direction = &directions_[3 * i];
      const double measured = std::max(0.0, range * (1 + p_.bias_rel) + p_.bias_abs);
      echoes_.push_back({measured, std::atan2(direction[1], direction[0]), std::asin(direction[2]),
                         mju_dot3(relative, ray),
                         reference * weights_[i] * std::pow(cosine, p_.specular_exponent) / (range * range)});
    }
  }

  // Repliement Doppler : la vitesse mesurée reste dans [-velocity_max, velocity_max[
  double Fold(double velocity) const {
    const double span = 2 * p_.velocity_max;
    return velocity - span * std::floor((velocity + p_.velocity_max) / span);
  }

  void WriteNearest(uint64_t sample, mjtNum* output) const {
    double nearest = -1;
    for (const Echo& echo : echoes_) {
      if (nearest < 0 || echo.range < nearest) nearest = echo.range;
    }
    if (nearest >= 0) {
      Random random(p_.seed, sample, 0);
      nearest += p_.range_noise * random.Gaussian();
      nearest = std::round(nearest / p_.range_resolution) * p_.range_resolution;
      nearest = std::clamp(nearest, p_.range_min, p_.range_max);
    }
    output[0] = nearest;
  }

  void WriteRangeDoppler(uint64_t sample, mjtNum* output) const {
    const int nrange = p_.range_bins(), nvelocity = p_.velocity_bins();
    for (const Echo& echo : echoes_) {
      const int r = std::min(nrange - 1, static_cast<int>(echo.range / p_.range_resolution));
      // Cases centrées sur les multiples de velocity_resolution : la vitesse nulle est au centre d'une case
      const int v = static_cast<int>(std::round((Fold(echo.velocity) + p_.velocity_max) / p_.velocity_resolution));
      output[r * nvelocity + v % nvelocity] += echo.power;
    }
    // Bruit thermique de puissance moyenne 1 (loi exponentielle), puis conversion en dB
    for (int i = 0; i < nrange * nvelocity; i++) {
      Random random(p_.seed, sample, i);
      output[i] = 10 * std::log10(output[i] - std::log(random.Uniform()));
    }
  }

  void WriteTargets(uint64_t sample, mjtNum* output) const {
    using Key = std::tuple<int, int, int, int>;
    struct Cell {
      double power = 0, range = 0, azimuth = 0, elevation = 0, velocity = 0;
    };
    // Regroupement des échos par case (distance, vitesse, azimut, élévation)
    std::map<Key, Cell> cells;
    for (const Echo& echo : echoes_) {
      const double velocity = Fold(echo.velocity);
      if (std::abs(velocity) < p_.min_velocity) continue;
      Cell& cell = cells[{static_cast<int>(std::floor(echo.range / p_.range_resolution)),
                          static_cast<int>(std::round(velocity / p_.velocity_resolution)),
                          static_cast<int>(std::round(echo.azimuth / p_.angle_resolution)),
                          static_cast<int>(std::round(echo.elevation / p_.angle_resolution))}];
      cell.power += echo.power;
      cell.range += echo.power * echo.range;
      cell.azimuth += echo.power * echo.azimuth;
      cell.elevation += echo.power * echo.elevation;
      cell.velocity += echo.power * velocity;
    }

    // Une cible est une case plus puissante que toutes ses voisines et que le seuil
    std::vector<Echo> targets;
    for (const auto& [key, cell] : cells) {
      if (10 * std::log10(cell.power) < p_.threshold) continue;
      bool peak = true;
      for (int n = 0; n < 81 && peak; n++) {
        if (n == 40) continue;
        const Key neighbor{std::get<0>(key) + n % 3 - 1, std::get<1>(key) + n / 3 % 3 - 1,
                           std::get<2>(key) + n / 9 % 3 - 1, std::get<3>(key) + n / 27 - 1};
        const auto found = cells.find(neighbor);
        if (found == cells.end()) continue;
        // À puissance égale, la première case l'emporte
        peak = found->second.power < cell.power || (found->second.power == cell.power && n > 40);
      }
      if (peak) {
        targets.push_back({cell.range / cell.power, cell.azimuth / cell.power, cell.elevation / cell.power,
                           cell.velocity / cell.power, cell.power});
      }
    }
    std::stable_sort(targets.begin(), targets.end(), [](const Echo& a, const Echo& b) { return a.power > b.power; });
    if (static_cast<int>(targets.size()) > p_.max_targets) targets.resize(p_.max_targets);

    output[0] = static_cast<double>(targets.size());
    for (size_t i = 0; i < targets.size(); i++) {
      Random random(p_.seed, sample, i);
      mjtNum* target = output + 1 + kTargetSize * i;
      target[0] = std::max(0.0, targets[i].range + p_.range_noise * random.Gaussian());
      target[1] = targets[i].azimuth + p_.angle_noise * random.Gaussian();
      target[2] = targets[i].elevation + p_.angle_noise * random.Gaussian();
      target[3] = Fold(targets[i].velocity + p_.velocity_noise * random.Gaussian());
      target[4] = 10 * std::log10(targets[i].power);
    }
  }

  Params p_;
  double pending_ = -1;
  std::vector<mjtNum> directions_, weights_, rays_, normals_, distances_;
  std::vector<int> geoms_;
  std::vector<Echo> echoes_;
};

}  // namespace

void RegisterRadar() { RegisterDevice<Radar>(kAttributes, mjPLUGIN_SENSOR, mjSTAGE_VEL); }

}  // namespace robot_devices
