#include "imaging/camera_params.h"

#include <algorithm>
#include <cstring>

namespace robot_devices {
namespace {

template <size_t N>
std::array<double, N> ToArray(const std::vector<double>& values) {
  std::array<double, N> out{};
  std::copy_n(values.begin(), std::min(N, values.size()), out.begin());
  return out;
}

}  // namespace

CameraParams CameraParams::Parse(Config& config, const mjModel* m, int instance) {
  // Le préréglage change seulement les valeurs par défaut : toute clé écrite dans le MJCF l'emporte
  const bool webcam = config.Choice("preset", 0, {"none", "webcam"}) == 1;
  const auto pick = [webcam](double neutral, double preset) { return webcam ? preset : neutral; };

  CameraParams p{};
  p.sensor_height = config.Number("sensor_height", 0.0030, 1e-4, 0.1);
  p.f_number = config.Number("f_number", pick(0, 2.0), 0, 100);
  p.focus_distance = config.Number("focus_distance", 1.0, 0.01, 1e6);
  p.autofocus = config.Flag("autofocus", false);
  p.autofocus_time = config.Number("autofocus_time", 0.3, 0, 60);
  p.lens_blur = config.Number("lens_blur", pick(0, 0.5), 0, 5);
  p.distortion = ToArray<5>(config.Numbers("distortion", {0, 0, 0, 0, 0}, -10, 10));
  p.chromatic_aberration = config.Number("chromatic_aberration", 0, -0.05, 0.05);
  p.vignetting = config.Number("vignetting", pick(0, 0.2), 0, 0.99);
  p.exposure_time = config.Number("exposure_time", pick(0, 0.01), 0, 1);
  p.accumulate = config.Choice("motion_blur", 0, {"vector", "accumulate"}) == 1;
  p.motion_samples = config.Integer("motion_samples", 16, 2, 64);
  p.rolling_shutter = config.Number("rolling_shutter", pick(0, 0.02), 0, 1);
  p.full_well = config.Number("full_well", pick(0, 8000), 0, 1e7);
  p.read_noise = config.Number("read_noise", pick(0, 4), 0, 1e6);
  p.fixed_noise = config.Number("fixed_noise", pick(0, 0.005), 0, 1);
  p.dead_pixels = config.Number("dead_pixels", 0, 0, 1);
  p.bayer = config.Flag("bayer", webcam);
  p.brightness = config.Number("brightness", 1, 0, 100);
  p.gain = config.Number("gain", pick(1, 2), 0.01, 1000);
  p.auto_exposure = config.Flag("auto_exposure", false);
  p.ae_target = config.Number("ae_target", 0.45, 0.01, 1);
  p.ae_time = config.Number("ae_time", 0.3, 0, 60);
  p.ae_max_gain = config.Number("ae_max_gain", 8, 1, 1000);
  p.white_balance = ToArray<3>(config.Numbers("white_balance", {1, 1, 1}, 0, 100));
  p.gamma = config.Number("gamma", 1, 0.1, 10);
  p.sharpness = config.Number("sharpness", pick(0, 0.4), 0, 10);
  p.jpeg_quality = config.Integer("jpeg_quality", 0, 0, 100);
  p.bgr = config.Choice("channel_order", 0, {"rgb", "bgr"}) == 1;
  p.seed = static_cast<uint64_t>(config.Integer("seed", 0, 0, 2147483647));
  p.threads = config.Integer("threads", 0, 0, 256);

  if (p.read_noise > 0 && p.full_well == 0) config.Fail("read_noise requires full_well");
  const int sensor = FindSensor(m, instance);
  if (sensor < 0 || m->sensor_objtype[sensor] != mjOBJ_CAMERA) config.Fail("objtype must be \"camera\"");
  return p;
}

bool CameraParams::Distorts() const {
  return chromatic_aberration != 0 || std::any_of(distortion.begin(), distortion.end(), [](double k) { return k != 0; });
}

bool CameraParams::Develops() const {
  return lens_blur > 0 || vignetting > 0 || full_well > 0 || fixed_noise > 0 || dead_pixels > 0 || bayer ||
         brightness != 1 || auto_exposure || gamma != 1 || sharpness > 0 ||
         std::any_of(white_balance.begin(), white_balance.end(), [](double k) { return k != 1; });
}

int FindCameraInstance(const mjModel* m, int camera) {
  for (int i = 0; i < m->nsensor; i++) {
    if (m->sensor_type[i] != mjSENS_PLUGIN || m->sensor_objtype[i] != mjOBJ_CAMERA || m->sensor_objid[i] != camera) {
      continue;
    }
    const int instance = m->sensor_plugin[i];
    const mjpPlugin* plugin = instance < 0 ? nullptr : mjp_getPluginAtSlot(m->plugin[instance]);
    if (plugin && !std::strcmp(plugin->name, kCameraPlugin)) return instance;
  }
  return -1;
}

}  // namespace robot_devices
