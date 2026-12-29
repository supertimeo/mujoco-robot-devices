"""Capteurs et actionneurs réalistes pour MuJoCo.

Importer ce paquet suffit à rendre les plugins `robot_devices.*` utilisables dans un MJCF ou un MjSpec.
"""

import ctypes
import sys
from pathlib import Path

import mujoco

LIBRARY_PATH = Path(__file__).with_name("robot_devices.dll")

# La DLL lit directement les structures C de MuJoCo, qui changent d'une version à l'autre
if not (4, 0, 1) <= tuple(int(part) for part in mujoco.__version__.split(".")[:3]) < (4, 1, 0):
    raise ImportError(f"mujoco-robot-devices requires mujoco>=4.0.1,<4.1, found {mujoco.__version__}")

# PF_AVX2_INSTRUCTIONS_AVAILABLE = 40 (IsProcessorFeaturePresent, API Windows)
if sys.platform != "win32" or not ctypes.windll.kernel32.IsProcessorFeaturePresent(40):
    raise ImportError("mujoco-robot-devices requires Windows and a processor with AVX2")

mujoco.mj_loadPluginLibrary(str(LIBRARY_PATH))

from mujoco_robot_devices.interrupts import Pulse, attach_interrupt, detach_interrupt  # noqa: E402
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
    "Pulse",
    "add_camera_effects",
    "add_dc_encoder",
    "add_lidar",
    "add_radar",
    "add_servo",
    "add_stepper",
    "add_suction_cup",
    "attach_interrupt",
    "detach_interrupt",
]
