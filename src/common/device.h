// Enregistrement commun des plugins : chaque appareil est une classe C++ créée par instance et par mjData.
//
// Une classe d'appareil fournit :
//   struct Params { static Params Parse(Config&, const mjModel*, int instance); };
//   static int StateSize(const Params&), SensorSize(const Params&);
//   Device(const Params&, const mjModel*, int instance);
//   void Reset(const mjModel*, mjtNum* state);
//   void Compute(const mjModel*, mjData*, int instance, int capability);
//   void Advance(const mjModel*, mjData*, int instance);
#pragma once

#include <cmath>
#include <cstdint>

#include <mujoco/mujoco.h>

#include "common/config.h"

// Fonction exportée par la DLL, appelée depuis Python avec ctypes
#define ROBOT_DEVICES_API extern "C" __declspec(dllexport)

namespace robot_devices {

template <class Device>
Device* Get(const mjData* d, int instance) {
  return reinterpret_cast<Device*>(d->plugin_data[instance]);
}

template <class Device, int N>
void RegisterDevice(const char* const (&attributes)[N], int capabilities, int needstage) {
  mjpPlugin plugin;
  mjp_defaultPlugin(&plugin);
  plugin.name = Device::kName;
  plugin.nattribute = N;
  plugin.attributes = attributes;
  plugin.capabilityflags = capabilities;
  plugin.needstage = needstage;

  plugin.nstate = +[](const mjModel* m, int instance) {
    Config config(m, instance, Device::kName, true);
    return Device::StateSize(Device::Params::Parse(config, m, instance));
  };
  plugin.nsensordata = +[](const mjModel* m, int instance, int) {
    Config config(m, instance, Device::kName, true);
    return Device::SensorSize(Device::Params::Parse(config, m, instance));
  };
  plugin.init = +[](const mjModel* m, mjData* d, int instance) {
    Config config(m, instance, Device::kName);
    const typename Device::Params params = Device::Params::Parse(config, m, instance);
    if (!config.ok()) return -1;
    d->plugin_data[instance] = reinterpret_cast<uintptr_t>(new Device(params, m, instance));
    return 0;
  };
  plugin.destroy = +[](mjData* d, int instance) {
    delete Get<Device>(d, instance);
    d->plugin_data[instance] = 0;
  };
  plugin.copy = +[](mjData* dest, const mjModel*, const mjData* src, int instance) {
    const Device* source = Get<Device>(src, instance);
    if (!source) return;
    if (Device* target = Get<Device>(dest, instance)) {
      *target = *source;
    } else {
      dest->plugin_data[instance] = reinterpret_cast<uintptr_t>(new Device(*source));
    }
  };
  plugin.reset = +[](const mjModel* m, mjtNum* state, void* data, int) {
    static_cast<Device*>(data)->Reset(m, state);
  };
  plugin.compute = +[](const mjModel* m, mjData* d, int instance, int capability) {
    Get<Device>(d, instance)->Compute(m, d, instance, capability);
  };
  plugin.advance = +[](const mjModel* m, mjData* d, int instance) {
    Get<Device>(d, instance)->Advance(m, d, instance);
  };
  mjp_registerPlugin(&plugin);
}

inline mjtNum* State(const mjModel* m, mjData* d, int instance) {
  return d->plugin_state + m->plugin_stateadr[instance];
}

// Numéro d'échantillon d'un capteur cadencé à `rate` Hz (rate = 0 : à chaque pas)
inline double SampleIndex(double time, double rate, double timestep) {
  return std::floor(time * (rate > 0 ? rate : 1.0 / timestep) + 1e-6);
}

}  // namespace robot_devices
