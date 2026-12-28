"""Fait fonctionner tous les appareils décrits dans devices.xml. Ajouter --view pour la fenêtre 3D"""

import sys
from pathlib import Path

import mujoco
import mujoco.viewer

import mujoco_robot_devices  # noqa: F401  (charge les plugins)

model = mujoco.MjModel.from_xml_path(str(Path(__file__).with_name("devices.xml")))
data = mujoco.MjData(model)

if "--view" in sys.argv:
    mujoco.viewer.launch(model, data)
    sys.exit()

data.actuator("servo").ctrl = 45  # angle cible (degrés)
data.actuator("stepper").ctrl = 3200  # un tour complet : 200 pas x 16 micro-pas
data.actuator("wheel").ctrl = 0.5  # moitié de la vitesse maximale
data.actuator("pump").ctrl = 1
data.actuator("arm").ctrl = -0.12  # descend la ventouse sur la boîte
mujoco.mj_step(model, data, 1000)
data.actuator("arm").ctrl = 0.1  # soulève la boîte
mujoco.mj_step(model, data, 1000)

scan = data.sensor("lidar").data
print(f"lidar            : {scan[0]:.3f} m devant, {(scan > 0).sum()} échos sur {len(scan)}")
print(f"ultrasons        : {data.sensor('ultrasonic').data[0]:.3f} m")
print(f"servomoteur      : {float(data.joint('servo').qpos[0]) * 57.29578:.1f} degrés")
print("pas à pas        : commandés {:.0f}, réalisés {:.0f}, perdus {:.0f}".format(*data.sensor("steps").data))
print("codeur           : {:.0f} impulsions pendant le pas, {:.0f} au total".format(*data.sensor("encoder").data))
print("ventouse         : {:.0f} Pa, étanchéité {:.0%}, {:.1f} N".format(*data.sensor("vacuum").data))
print(f"hauteur de boîte : {data.body('box').xpos[2]:.3f} m")
