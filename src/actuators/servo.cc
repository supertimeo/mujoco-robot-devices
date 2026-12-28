// Servomoteur : ctrl est l'angle cible, l'asservissement est interne comme dans un vrai servo.
#include <algorithm>
#include <cmath>

#include "actuators/shaft.h"
#include "common/device.h"
#include "common/random.h"

namespace robot_devices {
namespace {

constexpr const char* kAttributes[] = {"stall_torque", "time_60deg", "unit",       "range",       "pulse_range",
                                       "deadband",     "resolution", "backlash",   "update_rate", "full_power_error",
                                       "tolerance",    "angle_error", "seed"};
constexpr double kDeg = mjPI / 180;

class Servo {
 public:
  static constexpr const char* kName = "robot_devices.servo";

  struct Params {
    enum Unit { kRadian, kDegree, kPulse } unit;
    double stall_torque, no_load_speed, range[2], pulse_range[2];
    double deadband, resolution, backlash, update_rate, full_power_error, tolerance, angle_error;
    uint64_t seed;

    static Params Parse(Config& c, const mjModel* m, int instance) {
      Params p;
      p.stall_torque = c.Number("stall_torque", 1, 1e-9, 1e6);
      p.no_load_speed = 60 * kDeg / c.Number("time_60deg", 0.15, 1e-6, 1e4);
      p.unit = static_cast<Unit>(c.Choice("unit", kRadian, {"rad", "deg", "us"}));
      const auto range = c.Numbers("range", {-90, 90}, -1e6, 1e6);
      const auto pulse = c.Numbers("pulse_range", {500, 2500}, 0, 1e6);
      for (int i = 0; i < 2; i++) {
        p.range[i] = range[i] * kDeg;
        p.pulse_range[i] = pulse[i];
      }
      p.deadband = c.Number("deadband", 0.5, 0, 360) * kDeg;
      p.resolution = c.Number("resolution", 0, 0, 360) * kDeg;
      p.backlash = c.Number("backlash", 0, 0, 360) * kDeg;
      p.update_rate = c.Number("update_rate", 50, 0, 1e6);
      p.full_power_error = c.Number("full_power_error", 5, 1e-3, 360) * kDeg;
      p.tolerance = c.Number("tolerance", 0, 0, 0.9);
      p.angle_error = c.Number("angle_error", 0, 0, 90) * kDeg;
      p.seed = static_cast<uint64_t>(c.Integer("seed", 0, 0, 2147483647));
      if (p.range[1] <= p.range[0]) c.Fail("'range' must be increasing");
      if (p.pulse_range[1] <= p.pulse_range[0]) c.Fail("'pulse_range' must be increasing");
      if (FindActuator(m, instance) < 0) c.Fail("the plugin needs an actuator");
      return p;
    }
  };

  // État : consigne reçue, numéro de la trame, position dans le jeu, puis état de l'arbre
  static int StateSize(const Params&) { return 3 + Shaft::kStateSize; }
  static int SensorSize(const Params&) { return 0; }

  Servo(const Params& p, const mjModel* m, int instance) : p_(p) {
    const uint64_t seed = ElementSeed(m, mjOBJ_ACTUATOR, FindActuator(m, instance), p.seed);
    p_.no_load_speed *= 1 + p.tolerance * ManufacturingError(seed, 0);
    p_.stall_torque *= 1 + p.tolerance * ManufacturingError(seed, 1);
    center_error_ = p.angle_error / 2 * ManufacturingError(seed, 2);
    travel_error_ = p.angle_error / 2 * ManufacturingError(seed, 3);
  }

  void Reset(const mjModel*, mjtNum* state) {
    mju_zero(state, 3 + Shaft::kStateSize);
    state[1] = -1;
  }

  void Compute(const mjModel* m, mjData* d, int instance, int) {
    const int actuator = FindActuator(m, instance), output = m->actuator_outadr[actuator];
    const mjtNum* state = State(m, d, instance);

    // La consigne n'est lue qu'à chaque trame de commande
    frame_ = SampleIndex(d->time, p_.update_rate, m->opt.timestep);
    target_ = frame_ > state[1] ? Target(d->ctrl[m->actuator_ctrladr[actuator]]) : state[0];
    gap_ = state[2];

    shaft_.Read(m, d, output, state + 3);
    // Sous-pas assez courts devant la constante de temps mécanique et l'oscillation de l'asservissement
    const double rate = std::max(p_.stall_torque / (p_.no_load_speed * shaft_.inertia),
                                 std::sqrt(p_.stall_torque / (p_.full_power_error * shaft_.inertia)));
    const int substeps = static_cast<int>(std::clamp(m->opt.timestep * rate / 0.1, 4.0, 200.0));

    d->actuator_force[output] = shaft_.Drive(substeps, [&](double q, double v, double, double h) {
      const double error = target_ - q;
      // Dans la zone morte, le moteur n'est plus alimenté et freine
      const double drive = std::abs(error) <= p_.deadband / 2 ? 0 : std::clamp(error / p_.full_power_error, -1.0, 1.0);
      const double torque = p_.stall_torque * (drive - v / p_.no_load_speed);
      if (p_.backlash <= 0) return torque;
      // Jeu d'engrenages : aucun couple transmis tant que les dents ne se touchent pas
      const double limit = p_.backlash / 2;
      const bool engaged = torque > 0 ? gap_ >= limit : gap_ <= -limit;
      if (engaged) return torque;
      gap_ = std::clamp(gap_ + h * (drive * p_.no_load_speed - v), -limit, limit);
      return 0.0;
    });
  }

  void Advance(const mjModel* m, mjData* d, int instance) {
    mjtNum* state = State(m, d, instance);
    state[0] = target_;
    state[1] = frame_;
    state[2] = gap_;
    shaft_.Save(d->actuator_force[m->actuator_outadr[FindActuator(m, instance)]], state + 3);
  }

 private:
  double Target(double command) const {
    if (p_.unit == Params::kDegree) command *= kDeg;
    if (p_.unit == Params::kPulse) {
      const double ratio = (command - p_.pulse_range[0]) / (p_.pulse_range[1] - p_.pulse_range[0]);
      command = p_.range[0] + ratio * (p_.range[1] - p_.range[0]);
    }
    if (p_.resolution > 0) command = std::round(command / p_.resolution) * p_.resolution;
    command = std::clamp(command, p_.range[0], p_.range[1]);
    // Le servo mesure mal son propre angle : centre décalé et course un peu trop longue ou trop courte
    const double middle = (p_.range[0] + p_.range[1]) / 2, half = (p_.range[1] - p_.range[0]) / 2;
    return command + center_error_ + travel_error_ * (command - middle) / half;
  }

  Params p_;
  double center_error_ = 0, travel_error_ = 0;
  double target_ = 0, frame_ = -1, gap_ = 0;
  Shaft shaft_;
};

}  // namespace

void RegisterServo() { RegisterDevice<Servo>(kAttributes, mjPLUGIN_ACTUATOR, mjSTAGE_NONE); }

}  // namespace robot_devices
