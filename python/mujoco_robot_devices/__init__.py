"""Capteurs et actionneurs réalistes pour MuJoCo.

Importer ce paquet suffit à rendre les plugins `robot_devices.*` utilisables dans un MJCF ou un MjSpec.
"""

from pathlib import Path

import mujoco

LIBRARY_PATH = Path(__file__).with_name("robot_devices.dll")

# La DLL lit directement les structures C de MuJoCo, qui changent d'une version à l'autre
if not (4, 0, 1) <= tuple(int(part) for part in mujoco.__version__.split(".")[:3]) < (4, 1, 0):
    raise ImportError(f"mujoco-robot-devices requires mujoco>=4.0.1,<4.1, found {mujoco.__version__}")

mujoco.mj_loadPluginLibrary(str(LIBRARY_PATH))

from mujoco_robot_devices.spec import (  # noqa: E402  (les plugins doivent être chargés avant)
    add_camera_effects,
    add_dc_encoder,
    add_lidar,
    add_radar,
    add_servo,
    add_stepper,
    add_suction_cup,
)

__all__ = [
    "LIBRARY_PATH",
    "add_camera_effects",
    "add_dc_encoder",
    "add_lidar",
    "add_radar",
    "add_servo",
    "add_stepper",
    "add_suction_cup",
]
