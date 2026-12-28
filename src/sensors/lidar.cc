// Lidar rotatif ou fixe : mesures de distance et d'intensité par lancer de rayons.
//
// Repère du site : X vers l'avant, Y à gauche, Z vers le haut. L'azimut tourne de X vers Y.
#include <algorithm>
#include <cmath>
#include <vector>

#include "common/device.h"
#include "common/random.h"

namespace robot_devices {
namespace {

constexpr const char* kAttributes[] = {
    "channels", "vertical_fov", "horizontal_fov", "samples", "rate", "mode", "direction", "range_min", "range_max",
    "range_dark", "noise_abs", "noise_rel", "bias_abs", "bias_rel", "resolution", "dropout", "output", "geom_groups", "seed"};

class Lidar {
 public:
  static constexpr const char* kName = "robot_devices.lidar";

  struct Params {
    int channels, samples;
    double elevation_min, elevation_max, horizontal_fov;
    double rate;
    bool rolling, clockwise, intensity;
    double range_min, range_max, range_dark;
    double noise_abs, noise_rel, bias_abs, bias_rel, resolution, dropout;
    mjtByte groups[mjNGROUP];
    uint64_t seed;

    static Params Parse(Config& c, const mjModel* m, int instance) {
      constexpr double kDeg = mjPI / 180;
      Params p;
      p.channels = c.Integer("channels", 1, 1, 1024);
      p.samples = c.Integer("samples", 360, 1, 100000);
      const auto vertical = c.Numbers("vertical_fov", {0, 0}, -90, 90);
      p.elevation_min = vertical[0] * kDeg;
      p.elevation_max = vertical[1] * kDeg;
      p.horizontal_fov = c.Number("horizontal_fov", 360, 0, 360) * kDeg;
      p.rate = c.Number("rate", 10, 1e-3, 1e5);
      p.rolling = c.Choice("mode", 0, {"rolling", "snapshot"}) == 0;
      p.clockwise = c.Choice("direction", 0, {"ccw", "cw"}) == 1;
      p.range_min = c.Number("range_min", 0.05, 0, 1e4);
      p.range_max = c.Number("range_max", 12, 1e-3, 1e5);
      p.range_dark = c.Number("range_dark", 0, 0, 1e5);
      p.noise_abs = c.Number("noise_abs", 0, 0, 100);
      p.noise_rel = c.Number("noise_rel", 0, 0, 1);
      p.bias_abs = c.Number("bias_abs", 0, 0, 100);
      p.bias_rel = c.Number("bias_rel", 0, 0, 0.9);
      p.resolution = c.Number("resolution", 0, 0, 100);
      p.dropout = c.Number("dropout", 0, 0, 1);
      p.intensity = c.Choice("output", 0, {"distance", "distance intensity"}) == 1;
      const auto groups = c.Numbers("geom_groups", std::vector<double>(mjNGROUP, 1), 0, 1);
      for (int i = 0; i < mjNGROUP; i++) p.groups[i] = groups[i] > 0.5;
      p.seed = static_cast<uint64_t>(c.Integer("seed", 0, 0, 2147483647));

      if (p.range_max <= p.range_min) c.Fail("'range_max' must be greater than 'range_min'");
      const int sensor = FindSensor(m, instance);
      if (sensor >= 0 && m->sensor_objtype[sensor] != mjOBJ_SITE) c.Fail("the sensor must be attached to a site");
      return p;
    }
  };

  // État : indice du dernier rayon balayé (rolling) ou du dernier tour mesuré (snapshot), -1 au départ
  static int StateSize(const Params&) { return 1; }
  static int SensorSize(const Params& p) { return p.channels * p.samples * (p.intensity ? 2 : 1); }

  Lidar(const Params& p, const mjModel* m, int instance) : p_(p) {
    p_.seed = ElementSeed(m, mjOBJ_SENSOR, FindSensor(m, instance), p.seed);
    p_.bias_abs *= ManufacturingError(p_.seed, 0);
    p_.bias_rel *= ManufacturingError(p_.seed, 1);

    // Directions fixes dans le repère du site, colonne par colonne
    directions_.reserve(3 * static_cast<size_t>(p.samples) * p.channels);
    const bool full_turn = p.horizontal_fov > 2 * mjPI - 1e-9;
    for (int s = 0; s < p.samples; s++) {
      double azimuth;
      if (full_turn) {
        azimuth = p.horizontal_fov * s / p.samples;
      } else {
        azimuth = p.samples > 1 ? p.horizontal_fov * (static_cast<double>(s) / (p.samples - 1) - 0.5) : 0;
      }
      if (p.clockwise) azimuth = -azimuth;
      for (int c = 0; c < p.channels; c++) {
        const double blend = p.channels > 1 ? static_cast<double>(c) / (p.channels - 1) : 0.5;
        const double elevation = p.elevation_min + (p.elevation_max - p.elevation_min) * blend;
        directions_.push_back(std::cos(elevation) * std::cos(azimuth));
        directions_.push_back(std::cos(elevation) * std::sin(azimuth));
        directions_.push_back(std::sin(elevation));
      }
    }
  }

  void Reset(const mjModel*, mjtNum* state) {
    state[0] = -1;
    pending_ = -1;
  }

  void Compute(const mjModel* m, mjData* d, int instance, int) {
    const int sensor = FindSensor(m, instance);
    if (sensor < 0) return;
    mjtNum* output = d->sensordata + m->sensor_adr[sensor];
    const double last = State(m, d, instance)[0];
    if (last < 0) mju_fill(output, -1, m->sensor_dim[sensor]);

    // Colonnes à mesurer depuis le dernier pas
    const double timestep = m->opt.timestep;
    double first, count;
    if (p_.rolling) {
      pending_ = SampleIndex(d->time, p_.rate * p_.samples, timestep);
      count = std::min<double>(pending_ - last, p_.samples);
      first = pending_ - count + 1;
    } else {
      pending_ = SampleIndex(d->time, p_.rate, timestep);
      count = pending_ > last ? p_.samples : 0;
      first = pending_ * p_.samples;
    }
    if (count <= 0) return;
    Scan(m, d, m->sensor_objid[sensor], static_cast<int64_t>(first), static_cast<int>(count), output);
  }

  void Advance(const mjModel* m, mjData* d, int instance) { State(m, d, instance)[0] = pending_; }

 private:
  void Scan(const mjModel* m, mjData* d, int site, int64_t first, int count, mjtNum* output) {
    const int nray = count * p_.channels;
    rays_.resize(3 * nray);
    normals_.resize(3 * nray);
    distances_.resize(nray);
    geoms_.resize(nray);

    const mjtNum* rotation = d->site_xmat + 9 * site;
    for (int i = 0; i < count; i++) {
      const size_t column = static_cast<size_t>((first + i) % p_.samples) * p_.channels;
      for (int c = 0; c < p_.channels; c++) {
        mju_mulMatVec3(&rays_[3 * (i * p_.channels + c)], rotation, &directions_[3 * (column + c)]);
      }
    }
    // Un rayon parti de l'intérieur d'un objet touche sa surface : le corps porteur est exclu
    mj_multiRay(m, d, d->site_xpos + 3 * site, rays_.data(), p_.groups, 1, ExcludedBody(m, site), geoms_.data(),
                distances_.data(), normals_.data(), nray, p_.range_max * 1.1 + 1);

    const int block = p_.samples * p_.channels;
    for (int i = 0; i < count; i++) {
      const int64_t ray_index = first + i;
      const int sample = static_cast<int>(ray_index % p_.samples);
      for (int c = 0; c < p_.channels; c++) {
        const int ray = i * p_.channels + c;
        double intensity = 0;
        const double distance = Measure(m, ray, ray_index, c, &intensity);
        output[c * p_.samples + sample] = distance;
        if (p_.intensity) output[block + c * p_.samples + sample] = intensity;
      }
    }
  }

  // Distance mesurée (-1 sans écho) et intensité renvoyée dans [0, 1]
  double Measure(const mjModel* m, int ray, int64_t ray_index, int channel, double* intensity) const {
    double distance = distances_[ray];
    if (distance < 0 || geoms_[ray] < 0) return -1;

    // Surface diffuse : l'écho dépend de la clarté de la surface et de l'angle d'incidence
    const int material = m->geom_matid[geoms_[ray]];
    const float* rgba = material >= 0 ? m->mat_rgba + 4 * material : m->geom_rgba + 4 * geoms_[ray];
    const double reflectivity = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2];
    const double echo = std::min(1.0, reflectivity * std::abs(mju_dot3(&normals_[3 * ray], &rays_[3 * ray])));

    // Portée réduite sur les surfaces sombres : range_dark est la portée à 10 % de réflectivité
    double reach = p_.range_max;
    if (p_.range_dark > 0) reach = std::min(reach, p_.range_dark * std::sqrt(echo / 0.1));

    Random random(p_.seed, static_cast<uint64_t>(ray_index), channel);
    if (random.Uniform() < p_.dropout) return -1;
    distance += p_.bias_abs + p_.bias_rel * distance +
                random.Gaussian() * std::hypot(p_.noise_abs, p_.noise_rel * distance);
    if (p_.resolution > 0) distance = std::round(distance / p_.resolution) * p_.resolution;
    if (distance < p_.range_min || distance > reach) return -1;
    *intensity = echo;
    return distance;
  }

  Params p_;
  double pending_ = -1;
  std::vector<mjtNum> directions_, rays_, normals_, distances_;
  std::vector<int> geoms_;
};

}  // namespace

void RegisterLidar() { RegisterDevice<Lidar>(kAttributes, mjPLUGIN_SENSOR, mjSTAGE_POS); }

}  // namespace robot_devices
