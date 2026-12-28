// Moteur pas à pas en boucle ouverte, avec son driver : ctrl est un nombre d'impulsions (micro-pas).
//
// La position zéro est celle du rotor à la mise sous tension (premier pas après une réinitialisation).
#include <algorithm>
#include <cmath>
#include <vector>

#include "actuators/shaft.h"
#include "common/device.h"
#include "common/random.h"

namespace robot_devices {
namespace {

constexpr const char* kAttributes[] = {"steps_per_revolution", "microsteps",    "holding_torque", "detent_torque",
                                       "corner_speed",         "damping_ratio", "input",          "max_speed",
                                       "acceleration",         "tolerance",     "step_error",     "seed"};

class Stepper {
 public:
  static constexpr const char* kName = "robot_devices.stepper";

  struct Params {
    int steps, microsteps;
    double holding_torque, detent_torque, corner_speed, damping_ratio, max_speed, acceleration;
    double tolerance, step_error;
    uint64_t seed;
    bool velocity_input;

    static Params Parse(Config& c, const mjModel* m, int instance) {
      Params p;
      p.steps = c.Integer("steps_per_revolution", 200, 4, 100000);
      p.microsteps = c.Integer("microsteps", 1, 1, 1024);
      p.holding_torque = c.Number("holding_torque", 0.4, 1e-9, 1e6);
      p.detent_torque = c.Number("detent_torque", 0, 0, 1e6);
      p.corner_speed = c.Number("corner_speed", 0, 0, 1e6) * 2 * mjPI;  // tr/s
      p.damping_ratio = c.Number("damping_ratio", 0.1, 0, 10);
      p.velocity_input = c.Choice("input", 0, {"position", "velocity"}) == 1;
      p.max_speed = c.Number("max_speed", 0, 0, 1e9);
      p.acceleration = c.Number("acceleration", 0, 0, 1e12);
      p.tolerance = c.Number("tolerance", 0, 0, 0.9);
      p.step_error = c.Number("step_error", 0, 0, 0.5);
      p.seed = static_cast<uint64_t>(c.Integer("seed", 0, 0, 2147483647));
      if (p.steps % 4) c.Fail("'steps_per_revolution' must be a multiple of 4");
      if (FindActuator(m, instance) < 0) c.Fail("the plugin needs an actuator");
      return p;
    }
  };

  enum { kPulses, kSpeed, kMeanSpeed, kOrigin, kShaft, kStateSize = kShaft + Shaft::kStateSize };
  static int StateSize(const Params&) { return kStateSize; }
  static int SensorSize(const Params&) { return 3; }  // impulsions commandées, réalisées, pas entiers perdus

  Stepper(const Params& p, const mjModel* m, int instance) : p_(p) {
    const uint64_t seed = ElementSeed(m, mjOBJ_ACTUATOR, FindActuator(m, instance), p.seed);
    p_.holding_torque *= 1 + p.tolerance * ManufacturingError(seed, 0);
    p_.detent_torque *= 1 + p.tolerance * ManufacturingError(seed, 1);
    if (p.step_error <= 0) return;
    // Le pas 0 sert d'origine : son écart est nul par définition
    step_errors_.resize(p.steps);
    for (int i = 1; i < p.steps; i++) step_errors_[i] = p.step_error * ManufacturingError(seed, 1 + i);
  }

  void Reset(const mjModel*, mjtNum* state) { mju_zero(state, kStateSize); }

  void Compute(const mjModel* m, mjData* d, int instance, int capability) {
    const int actuator = FindActuator(m, instance), output = m->actuator_outadr[actuator];
    const mjtNum* state = State(m, d, instance);
    const double pulse = 2 * mjPI / (static_cast<double>(p_.steps) * p_.microsteps);
    origin_ = state[kShaft] > 0 ? state[kOrigin] : d->actuator_length[output];

    if (capability & mjPLUGIN_SENSOR) {
      const int sensor = FindSensor(m, instance);
      if (sensor < 0) return;
      mjtNum* data = d->sensordata + m->sensor_adr[sensor];
      data[0] = std::round(state[kPulses]);
      data[1] = (d->actuator_length[output] - origin_) / pulse;
      // Un décrochage fait sauter le rotor d'un nombre entier de périodes de 4 pas
      data[2] = 4 * std::round((data[0] - data[1]) / (4.0 * p_.microsteps));
      return;
    }

    const double timestep = m->opt.timestep, start = state[kPulses];
    Generate(d->ctrl[m->actuator_ctrladr[actuator]], start, state[kSpeed], timestep);
    // Vitesse lissée sur 10 ms : une consigne qui avance par à-coups garde une vitesse moyenne
    mean_speed_ = state[kMeanSpeed] + ((pulses_ - start) / timestep - state[kMeanSpeed]) * std::min(1.0, timestep / 0.01);

    shaft_.Read(m, d, output, state + kShaft);
    const double teeth = p_.steps / 4.0;  // périodes électriques par tour
    const double field_speed = mean_speed_ * pulse;
    const double raw_speed = (pulses_ - start) * pulse / timestep;
    double peak = p_.holding_torque;
    if (p_.corner_speed > 0) peak /= std::hypot(1, field_speed / p_.corner_speed);
    const double damping = 2 * p_.damping_ratio * std::sqrt(p_.holding_torque * teeth * shaft_.inertia);

    // Sous-pas assez courts pour suivre la rotation du champ et l'oscillation du rotor
    const double field = teeth * std::max(std::abs(shaft_.velocity), std::abs(raw_speed));
    const double natural = std::sqrt(p_.holding_torque * teeth / shaft_.inertia);
    const int substeps = static_cast<int>(std::clamp(timestep * std::max(field / 0.1, natural / 0.05), 4.0, 400.0));

    d->actuator_force[output] = shaft_.Drive(substeps, [&](double q, double v, double progress, double) {
      const double commanded = FieldPosition(std::round(start + (pulses_ - start) * progress)) * pulse;
      const double angle = q - origin_;
      const double phase = teeth * (commanded - angle);
      // Synchronisé, le rotor est amorti vers la vitesse du champ. Décroché (glissement bien plus rapide que son
      // oscillation propre), il n'est plus entraîné et freine vers l'arrêt
      const double slip = std::max(std::abs(field_speed - v), std::abs(raw_speed - v));
      const double sync = 1 / (1 + mju_pow(teeth * slip / (3 * natural), 4));
      return peak * std::sin(phase) + damping * (sync * field_speed - v) -
             p_.detent_torque * std::sin(p_.steps * angle);
    });
  }

  void Advance(const mjModel* m, mjData* d, int instance) {
    mjtNum* state = State(m, d, instance);
    state[kPulses] = pulses_;
    state[kSpeed] = speed_;
    state[kMeanSpeed] = mean_speed_;
    state[kOrigin] = origin_;
    shaft_.Save(d->actuator_force[m->actuator_outadr[FindActuator(m, instance)]], state + kShaft);
  }

 private:
  // Position d'équilibre du rotor, en impulsions : chaque pas a son propre écart, qui ne se cumule pas
  double FieldPosition(double pulses) const {
    if (step_errors_.empty()) return pulses;
    const double step = std::floor(pulses / p_.microsteps), blend = pulses / p_.microsteps - step;
    const int64_t index = (static_cast<int64_t>(step) % p_.steps + p_.steps) % p_.steps;
    const double error = (1 - blend) * step_errors_[index] + blend * step_errors_[(index + 1) % p_.steps];
    return pulses + error * p_.microsteps;
  }

  // Impulsions émises par le driver pendant le pas, avec vitesse et accélération limitées si demandé
  void Generate(double command, double pulses, double speed, double timestep) {
    const double max_speed = p_.max_speed > 0 ? p_.max_speed : 1e12;
    const double max_change = p_.acceleration > 0 ? p_.acceleration * timestep : 1e15;
    if (p_.velocity_input) {
      command = std::clamp(command, -max_speed, max_speed);
      speed_ = speed + std::clamp(command - speed, -max_change, max_change);
      pulses_ = pulses + speed_ * timestep;
      return;
    }
    const double target = std::round(command), distance = target - pulses;
    double wanted = std::min(max_speed, std::abs(distance) / timestep);
    if (p_.acceleration > 0) {
      // Vitesse permettant encore de s'arrêter sur la cible
      wanted = std::min(wanted, std::sqrt(max_change * max_change / 4 + 2 * p_.acceleration * std::abs(distance)) - max_change / 2);
    }
    speed_ = speed + std::clamp(std::copysign(wanted, distance) - speed, -max_change, max_change);
    pulses_ = pulses + speed_ * timestep;
    if (std::abs(target - pulses_) < 1e-3 && std::abs(speed_) <= max_change * 1.001) {
      pulses_ = target;
      if (p_.acceleration > 0) speed_ = 0;
    }
  }

  Params p_;
  std::vector<double> step_errors_;  // en pas entiers
  double pulses_ = 0, speed_ = 0, mean_speed_ = 0, origin_ = 0;
  Shaft shaft_;
};

}  // namespace

void RegisterStepper() { RegisterDevice<Stepper>(kAttributes, mjPLUGIN_ACTUATOR | mjPLUGIN_SENSOR, mjSTAGE_POS); }

}  // namespace robot_devices
