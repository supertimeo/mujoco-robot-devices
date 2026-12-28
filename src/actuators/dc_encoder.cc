// Moteur DC à codeur : l'actionneur fournit le couple, le capteur compte les impulsions du codeur.
//
// Plusieurs impulsions peuvent tomber dans un même pas de simulation : le capteur donne donc leur nombre.
#include <algorithm>
#include <cmath>

#include "actuators/shaft.h"
#include "common/device.h"
#include "common/random.h"

namespace robot_devices {
namespace {

constexpr const char* kAttributes[] = {"stall_torque", "no_load_rpm",           "input",         "nominal_voltage",
                                       "max_voltage",  "pulses_per_revolution", "encoder_ratio", "channels",
                                       "tolerance",    "pulse_error",           "seed"};

class DcEncoder {
 public:
  static constexpr const char* kName = "robot_devices.dc_encoder";

  struct Params {
    double stall_torque, no_load_speed, command_scale, command_limit, pulses_per_radian;
    double tolerance, pulse_error;
    int64_t pattern;  // impulsions par tour du codeur : le motif d'irrégularités se répète à chaque tour
    bool signed_count;
    uint64_t seed;

    static Params Parse(Config& c, const mjModel* m, int instance) {
      Params p;
      p.stall_torque = c.Number("stall_torque", 1, 1e-9, 1e6);
      p.no_load_speed = c.Number("no_load_rpm", 300, 1e-6, 1e7) * 2 * mjPI / 60;
      const bool voltage = c.Choice("input", 0, {"normalized", "voltage"}) == 1;
      const double nominal = c.Number("nominal_voltage", 12, 1e-6, 1e6);
      const double maximum = c.Number("max_voltage", nominal, 1e-6, 1e6);
      p.command_scale = voltage ? 1 / nominal : 1;
      p.command_limit = maximum / nominal;
      const double pulses = c.Number("pulses_per_revolution", 11, 1e-6, 1e9);
      p.pulses_per_radian = pulses * c.Number("encoder_ratio", 1, 1e-6, 1e6) / (2 * mjPI);
      p.signed_count = c.Integer("channels", 2, 1, 2) == 2;
      p.tolerance = c.Number("tolerance", 0, 0, 0.9);
      p.pulse_error = c.Number("pulse_error", 0, 0, 0.45);
      p.pattern = std::max<int64_t>(1, std::llround(pulses));
      p.seed = static_cast<uint64_t>(c.Integer("seed", 0, 0, 2147483647));
      if (FindActuator(m, instance) < 0) c.Fail("the plugin needs an actuator");
      return p;
    }
  };

  enum { kEdge, kTotal, kOrigin, kShaft, kStateSize = kShaft + Shaft::kStateSize };
  static int StateSize(const Params&) { return kStateSize; }
  static int SensorSize(const Params&) { return 2; }  // impulsions du pas, total

  DcEncoder(const Params& p, const mjModel* m, int instance) : p_(p) {
    p_.seed = ElementSeed(m, mjOBJ_ACTUATOR, FindActuator(m, instance), p.seed);
    p_.no_load_speed *= 1 + p.tolerance * ManufacturingError(p_.seed, 0);
    p_.stall_torque *= 1 + p.tolerance * ManufacturingError(p_.seed, 1);
  }

  void Reset(const mjModel*, mjtNum* state) { mju_zero(state, kStateSize); }

  void Compute(const mjModel* m, mjData* d, int instance, int capability) {
    const int actuator = FindActuator(m, instance), output = m->actuator_outadr[actuator];
    const mjtNum* state = State(m, d, instance);

    // Une impulsion tous les 1/n tours. L'origine est au milieu de deux impulsions : pas de rebond à l'arrêt
    origin_ = state[kShaft] > 0 ? state[kOrigin] : d->actuator_length[output];
    edge_ = Count((d->actuator_length[output] - origin_) * p_.pulses_per_radian);
    double pulses = edge_ - state[kEdge];
    if (!p_.signed_count) pulses = std::abs(pulses);  // une seule voie : sens de rotation inconnu
    total_ = state[kTotal] + pulses;

    if (capability & mjPLUGIN_SENSOR) {
      const int sensor = FindSensor(m, instance);
      if (sensor < 0) return;
      d->sensordata[m->sensor_adr[sensor]] = pulses;
      d->sensordata[m->sensor_adr[sensor] + 1] = total_;
      return;
    }

    const double drive = std::clamp(d->ctrl[m->actuator_ctrladr[actuator]] * p_.command_scale, -p_.command_limit, p_.command_limit);
    shaft_.Read(m, d, output, state + kShaft);
    const double rate = p_.stall_torque / (p_.no_load_speed * shaft_.inertia);
    const int substeps = static_cast<int>(std::clamp(m->opt.timestep * rate / 0.05, 4.0, 200.0));
    d->actuator_force[output] = shaft_.Drive(substeps, [&](double, double v, double, double) {
      return p_.stall_torque * (drive - v / p_.no_load_speed);
    });
  }

  void Advance(const mjModel* m, mjData* d, int instance) {
    mjtNum* state = State(m, d, instance);
    state[kEdge] = edge_;
    state[kTotal] = total_;
    state[kOrigin] = origin_;
    shaft_.Save(d->actuator_force[m->actuator_outadr[FindActuator(m, instance)]], state + kShaft);
  }

 private:
  // Nombre d'impulsions entre l'origine et une position donnée en intervalles d'impulsions
  double Count(double position) const {
    const double count = std::round(position);
    if (p_.pulse_error <= 0) return count;
    if (position < Edge(count)) return count - 1;
    return position >= Edge(count + 1) ? count + 1 : count;
  }

  // Position de l'impulsion qui fait passer le compte de k - 1 à k, décalée par les défauts du codeur
  double Edge(double k) const {
    const int64_t index = (static_cast<int64_t>(k) % p_.pattern + p_.pattern) % p_.pattern;
    return k - 0.5 + p_.pulse_error * ManufacturingError(p_.seed, 2 + index);
  }

  Params p_;
  double edge_ = 0, total_ = 0, origin_ = 0;
  Shaft shaft_;
};

}  // namespace

void RegisterDcEncoder() { RegisterDevice<DcEncoder>(kAttributes, mjPLUGIN_ACTUATOR | mjPLUGIN_SENSOR, mjSTAGE_POS); }

}  // namespace robot_devices
