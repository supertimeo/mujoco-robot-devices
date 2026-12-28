#include <mujoco/mujoco.h>

namespace robot_devices {
void RegisterCamera();
void RegisterLidar();
void RegisterRadar();
void RegisterSuction();
void RegisterServo();
void RegisterStepper();
void RegisterDcEncoder();
}  // namespace robot_devices

mjPLUGIN_LIB_INIT(robot_devices) {
  robot_devices::RegisterCamera();
  robot_devices::RegisterLidar();
  robot_devices::RegisterRadar();
  robot_devices::RegisterSuction();
  robot_devices::RegisterServo();
  robot_devices::RegisterStepper();
  robot_devices::RegisterDcEncoder();
}
