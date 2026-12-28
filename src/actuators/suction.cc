// Ventouse à vide et sa pompe.
//
// L'actionneur est rattaché à un site placé au centre de la lèvre, axe Z vers l'objet à saisir.
// ctrl de 0 à 1 : puissance de la pompe ; ctrl négatif : ouverture de la vanne de mise à l'air.
#include <algorithm>
#include <cmath>
#include <vector>

#include "common/device.h"
#include "common/random.h"

namespace robot_devices {
namespace {

constexpr const char* kAttributes[] = {"diameter",    "max_vacuum", "flow",          "volume",
                                       "leak",        "orifice",    "seal_distance", "rim_rays",
                                       "tolerance",   "vacuum_bias", "vacuum_noise", "seed"};

constexpr double kAtmosphere = 101325;  // Pa
constexpr double kAirDensity = 1.204;   // kg/m³

class Suction {
 public:
  static constexpr const char* kName = "robot_devices.suction";

  struct Params {
    double area, radius, max_vacuum, flow, volume, leak, orifice, seal_distance;
    double tolerance, vacuum_bias, vacuum_noise;
    int rim_rays;
    uint64_t seed;

    static Params Parse(Config& c, const mjModel* m, int instance) {
      constexpr double kLitersPerMinute = 1e-3 / 60;
      Params p;
      const double diameter = c.Number("diameter", 0.03, 1e-4, 10);
      p.radius = diameter / 2;
      p.area = mjPI * p.radius * p.radius;
      p.max_vacuum = c.Number("max_vacuum", 60000, 0, kAtmosphere);
      p.flow = c.Number("flow", 5, 0, 1e6) * kLitersPerMinute;
      p.volume = c.Number("volume", 10, 1e-3, 1e6) * 1e-6;  // mL
      p.leak = c.Number("leak", 0.05, 0, 1e6) * kLitersPerMinute;
      const double orifice = c.Number("orifice", 0.003, 0, 1);
      p.orifice = mjPI * orifice * orifice / 4;
      p.seal_distance = c.Number("seal_distance", 0.002, 1e-6, 1);
      p.rim_rays = c.Integer("rim_rays", 12, 3, 360);
      p.tolerance = c.Number("tolerance", 0, 0, 0.9);
      p.vacuum_bias = c.Number("vacuum_bias", 0, 0, kAtmosphere);
      p.vacuum_noise = c.Number("vacuum_noise", 0, 0, kAtmosphere);
      p.seed = static_cast<uint64_t>(c.Integer("seed", 0, 0, 2147483647));

      const int actuator = FindActuator(m, instance);
      if (actuator < 0 || m->actuator_trntype[actuator] != mjTRN_SITE)
        c.Fail("the plugin needs an actuator attached to a site");
      return p;
    }
  };

  static int StateSize(const Params&) { return 1; }   // dépression (Pa)
  static int SensorSize(const Params&) { return 3; }  // dépression (Pa), étanchéité [0, 1], force (N)

  Suction(const Params& p, const mjModel* m, int instance) : p_(p) {
    p_.seed = ElementSeed(m, mjOBJ_ACTUATOR, FindActuator(m, instance), p.seed);
    p_.max_vacuum = std::min(kAtmosphere, p.max_vacuum * (1 + p.tolerance * ManufacturingError(p_.seed, 0)));
    p_.flow *= 1 + p.tolerance * ManufacturingError(p_.seed, 1);
    p_.vacuum_bias *= ManufacturingError(p_.seed, 2);
  }

  void Reset(const mjModel*, mjtNum* state) { state[0] = seal_ = force_ = 0; }

  void Compute(const mjModel* m, mjData* d, int instance, int capability) {
    const int actuator = FindActuator(m, instance);
    if (capability & mjPLUGIN_PASSIVE) ApplyForce(m, d, m->actuator_trnid[2 * actuator], State(m, d, instance)[0]);
    if (capability & mjPLUGIN_ACTUATOR) {
      // La force passe par qfrc_passive, pour agir aussi sur l'objet saisi
      mju_zero(d->actuator_force + m->actuator_outadr[actuator], m->actuator_outnum[actuator]);
    }
    if (capability & mjPLUGIN_SENSOR) {
      const int sensor = FindSensor(m, instance);
      if (sensor < 0) return;
      mjtNum* output = d->sensordata + m->sensor_adr[sensor];
      // Seule la dépression est une vraie mesure ; l'étanchéité et la force sont les valeurs exactes
      Random random(p_.seed, static_cast<uint64_t>(SampleIndex(d->time, 0, m->opt.timestep)), 0);
      output[0] = State(m, d, instance)[0] + p_.vacuum_bias + p_.vacuum_noise * random.Gaussian();
      output[1] = seal_;
      output[2] = force_;
    }
  }

  void Advance(const mjModel* m, mjData* d, int instance) {
    const int actuator = FindActuator(m, instance);
    const double command = std::clamp<double>(d->ctrl[m->actuator_ctrladr[actuator]], -1, 1);
    mjtNum* vacuum = State(m, d, instance);
    vacuum[0] = NextVacuum(vacuum[0], command, m->opt.timestep);
  }

 private:
  // Lance des rayons depuis la lèvre, cherche l'objet saisi et applique la force d'aspiration
  void ApplyForce(const mjModel* m, mjData* d, int site, double vacuum) {
    const mjtNum* center = d->site_xpos + 3 * site;
    const mjtNum* rotation = d->site_xmat + 9 * site;
    const int cup_body = m->site_bodyid[site];
    const mjtNum axis[3] = {rotation[2], rotation[5], rotation[8]};

    // Départ en retrait : la lèvre pénètre un peu dans l'objet quand elle est plaquée
    const double retreat = p_.radius / 2 + p_.seal_distance;
    seal_ = force_ = 0;
    std::vector<int> bodies;
    for (int i = 0; i < p_.rim_rays; i++) {
      const double angle = 2 * mjPI * i / p_.rim_rays;
      const mjtNum local[3] = {0.95 * p_.radius * std::cos(angle), 0.95 * p_.radius * std::sin(angle), -retreat};
      mjtNum start[3];
      mju_mulMatVec3(start, rotation, local);
      mju_addTo3(start, center);
      int geom = -1;
      const double distance = mj_ray(m, d, start, axis, nullptr, 1, ExcludedBody(m, site), &geom, nullptr) - retreat;
      if (geom < 0 || std::abs(distance) > p_.seal_distance) continue;
      bodies.push_back(m->geom_bodyid[geom]);
    }
    if (bodies.empty()) return;

    // L'objet saisi est celui que touche la plus grande partie de la lèvre
    int target = -1;
    ptrdiff_t touching = 0;
    for (int body : bodies) {
      const ptrdiff_t count = std::count(bodies.begin(), bodies.end(), body);
      if (count > touching) {
        touching = count;
        target = body;
      }
    }
    seal_ = static_cast<double>(touching) / p_.rim_rays;
    force_ = vacuum * p_.area * seal_;
    if (force_ <= 0) return;

    mjtNum pull[3], reaction[3];
    mju_scl3(pull, axis, -force_);
    mju_scl3(reaction, axis, force_);
    mj_applyFT(m, d, pull, nullptr, center, target, d->qfrc_passive);
    mj_applyFT(m, d, reaction, nullptr, center, cup_body, d->qfrc_passive);
  }

  // Bilan d'air du circuit : V/Patm dP/dt = débit de la pompe - fuites, résolu en implicite (toujours stable)
  double NextVacuum(double vacuum, double command, double timestep) const {
    if (p_.max_vacuum <= 0) return 0;
    const double pump = std::max(0.0, command);
    const double opening = std::min(1.0, 1 - seal_ + std::max(0.0, -command));
    const double gain = timestep * kAtmosphere / p_.volume;
    double low = 0, high = p_.max_vacuum;
    for (int i = 0; i < 50; i++) {
      const double next = (low + high) / 2;
      const double inflow = p_.flow * std::max(0.0, pump - next / p_.max_vacuum);
      const double outflow = p_.leak * next / p_.max_vacuum +
                             0.6 * p_.orifice * opening * std::sqrt(2 * next / kAirDensity);
      (next - vacuum - gain * (inflow - outflow) > 0 ? high : low) = next;
    }
    return (low + high) / 2;
  }

  Params p_;
  double seal_ = 0, force_ = 0;
};

}  // namespace

void RegisterSuction() {
  RegisterDevice<Suction>(kAttributes, mjPLUGIN_ACTUATOR | mjPLUGIN_PASSIVE | mjPLUGIN_SENSOR, mjSTAGE_VEL);
}

}  // namespace robot_devices
