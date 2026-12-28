// Plugin robot_devices.camera : porte et valide les réglages d'une caméra réaliste.
//
// Le moteur de MuJoCo ne fait pas de rendu : l'image est produite par mujoco_robot_devices.rendering, qui relit ces
// réglages. Ce capteur ne calcule donc rien ; sa seule valeur reste à 0.
#include "common/device.h"
#include "imaging/camera_params.h"

namespace robot_devices {
namespace {

class Camera {
 public:
  static constexpr const char* kName = kCameraPlugin;
  using Params = CameraParams;

  static int StateSize(const Params&) { return 0; }
  static int SensorSize(const Params&) { return 1; }

  Camera(const Params&, const mjModel*, int) {}
  void Reset(const mjModel*, mjtNum*) {}
  void Compute(const mjModel*, mjData*, int, int) {}
  void Advance(const mjModel*, mjData*, int) {}
};

}  // namespace

void RegisterCamera() {
  static const char* const attributes[] = {
      "preset",        "sensor_height", "f_number",       "focus_distance",       "autofocus",
      "autofocus_time", "lens_blur",    "distortion",     "chromatic_aberration", "vignetting",
      "exposure_time", "motion_blur",   "motion_samples", "rolling_shutter",      "full_well",
      "read_noise",    "fixed_noise",   "dead_pixels",    "bayer",                "brightness",
      "gain",          "auto_exposure", "ae_target",      "ae_time",              "ae_max_gain",
      "white_balance", "gamma",         "sharpness",      "jpeg_quality",         "channel_order", "seed",
      "threads"};
  RegisterDevice<Camera>(attributes, mjPLUGIN_SENSOR, mjSTAGE_POS);
}

}  // namespace robot_devices
