// Moteur DC à codeur : l'actionneur fournit le couple, le capteur compte les impulsions du codeur.
//
// Plusieurs impulsions peuvent tomber dans un même pas de simulation : le capteur donne donc leur nombre. Une fonction
// peut aussi être appelée à chaque impulsion, comme une interruption de microcontrôleur.
#include <algorithm>
#include <cmath>
#include <cstring>

#include "actuators/shaft.h"
#include "common/device.h"
#include "common/random.h"

namespace robot_devices {
namespace {

constexpr const char* kAttributes[] = {"stall_torque", "no_load_rpm",           "input",         "nominal_voltage",
                                       "max_voltage",  "pulses_per_revolution", "encoder_ratio", "channels",
                                       "tolerance",    "pulse_error",           "seed"};

// Fonction appelée à chaque impulsion : jeton de l'interruption, instant de l'impulsion (s), sens (1 ou -1)
using PulseCallback = void (*)(int64_t token, double time, int direction);

// Interruption attachée à un moteur. Elle appartient à un seul mjData : une copie de la simulation ne la reçoit pas
struct Interrupt {
  PulseCallback callback = nullptr;
  int64_t token = 0;

  Interrupt() = default;
  Interrupt(const Interrupt&) {}
  Interrupt& operator=(const Interrupt&) { return *this; }
};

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

  enum { kEdge, kTotal, kOrigin, kPosition, kShaft, kStateSize = kShaft + Shaft::kStateSize };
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

    // RK4 recalcule l'actionneur à des instants intermédiaires : seule la position en début de pas compte
    const bool stage = m->opt.integrator == mjINT_RK4 && !(capability & mjPLUGIN_SENSOR) && pending_ && d->time > time_ &&
                       d->time < time_ + 1.001 * m->opt.timestep;
    if (!stage) {
      // Une impulsion tous les 1/n tours. L'origine est au milieu de deux impulsions : pas de rebond à l'arrêt
      origin_ = state[kShaft] > 0 ? state[kOrigin] : d->actuator_length[output];
      position_ = (d->actuator_length[output] - origin_) * p_.pulses_per_radian;
      edge_ = Count(position_);
      time_ = d->time;
      pending_ = true;
    }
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
    const double first = state[kEdge], start = state[kPosition];
    pending_ = false;
    state[kEdge] = edge_;
    state[kPosition] = position_;
    state[kTotal] = total_;
    state[kOrigin] = origin_;
    shaft_.Save(d->actuator_force[m->actuator_outadr[FindActuator(m, instance)]], state + kShaft);
    if (interrupt.callback) Notify(first, start, time_ - m->opt.timestep, m->opt.timestep);
  }

  Interrupt interrupt;

 private:
  // Appelle l'interruption pour chaque impulsion passée depuis le pas précédent, dans l'ordre.
  // La fonction appelée peut modifier la simulation : seules des copies locales sont utilisées
  void Notify(double first, double start, double time, double timestep) const {
    const double last = edge_, end = position_, step = last > first ? 1 : -1;
    const int64_t token = interrupt.token;
    for (double count = first; count != last && interrupt.callback && interrupt.token == token; count += step) {
      // Instant de passage devant l'impulsion, à vitesse constante pendant le pas
      const double edge = Edge(step > 0 ? count + 1 : count);
      const double progress = end != start ? std::clamp((edge - start) / (end - start), 0.0, 1.0) : 1;
      interrupt.callback(token, time + progress * timestep, step < 0 && p_.signed_count ? -1 : 1);
    }
  }

  // Nombre d'impulsions entre l'origine et une position donnée en intervalles d'impulsions
  double Count(double position) const {
    const double count = std::round(position);
    if (p_.pulse_error <= 0) return count;
    if (position < Edge(count)) return count - 1;
    return position >= Edge(count + 1) ? count + 1 : count;
  }

  // Position de l'impulsion qui fait passer le compte de k - 1 à k, décalée par les défauts du codeur
  double Edge(double k) const {
    if (p_.pulse_error <= 0) return k - 0.5;
    const int64_t index = (static_cast<int64_t>(k) % p_.pattern + p_.pattern) % p_.pattern;
    return k - 0.5 + p_.pulse_error * ManufacturingError(p_.seed, 2 + index);
  }

  Params p_;
  double edge_ = 0, total_ = 0, origin_ = 0, position_ = 0, time_ = 0;
  bool pending_ = false;  // calculé, mais pas encore validé par advance
  Shaft shaft_;
};

}  // namespace

void RegisterDcEncoder() { RegisterDevice<DcEncoder>(kAttributes, mjPLUGIN_ACTUATOR | mjPLUGIN_SENSOR, mjSTAGE_POS); }

}  // namespace robot_devices

// Attache une interruption à un moteur (callback nul : la détache). Renvoie le jeton de la précédente, 0 s'il n'y en
// avait pas, ou -1 si l'actionneur n'est pas un moteur DC à codeur
ROBOT_DEVICES_API int64_t rd_dc_encoder_interrupt(const mjModel* m, mjData* d, int actuator,
                                                  robot_devices::PulseCallback callback, int64_t token) {
  using robot_devices::DcEncoder;
  const int instance = actuator >= 0 && actuator < m->nactuator ? m->actuator_plugin[actuator] : -1;
  const mjpPlugin* plugin = instance < 0 ? nullptr : mjp_getPluginAtSlot(m->plugin[instance]);
  if (!plugin || std::strcmp(plugin->name, DcEncoder::kName)) return -1;
  robot_devices::Interrupt& interrupt = robot_devices::Get<DcEncoder>(d, instance)->interrupt;
  const int64_t previous = interrupt.token;
  interrupt.callback = callback;
  interrupt.token = callback ? token : 0;
  return previous;
}
