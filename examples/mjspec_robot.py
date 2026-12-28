"""Petit robot à deux roues construit avec MjSpec : moteurs à codeur, lidar et télémètre à ultrasons

Les deux moteurs reçoivent la même commande mais diffèrent un peu, comme des vrais : le robot dévie.
"""

import math

import mujoco

import mujoco_robot_devices as devices

spec = mujoco.MjSpec()
spec.option.timestep = 0.002
spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 2, 0.3], pos=[2, 0, 0.3])

base = spec.worldbody.add_body(name="base", pos=[0, 0, 0.04])
base.add_freejoint()
base.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.07, 0.015], pos=[0, 0, 0.02], mass=1.5)
# Bille folle : sa priorité impose son faible frottement
base.add_geom(
    type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.02, 0, 0], pos=[-0.08, 0, -0.02], friction=[0.01, 0, 0], priority=1
)
base.add_site(name="top", pos=[0, 0, 0.08])
base.add_site(name="front", pos=[0.1, 0, 0.03])
for side, y in (("left", 0.09), ("right", -0.09)):
    wheel = base.add_body(name=f"{side}_wheel", pos=[0.05, y, 0])
    wheel.add_joint(name=side, axis=[0, 1, 0], armature=1e-3)
    wheel.add_geom(type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=[0.04, 0.012, 0.04], mass=0.05)
    devices.add_dc_encoder(
        spec, side, side, sensor=f"{side}_encoder", stall_torque=0.5, no_load_rpm=200, pulses_per_revolution=360,
        tolerance=0.05,
    )  # fmt: skip
devices.add_lidar(spec, "lidar", "top", samples=360, rate=10, range_max=8, noise_abs=0.01, bias_abs=0.045)
devices.add_radar(
    spec, "ultrasonic", "front", output="nearest", fov=(30, 30), rays=(21, 21),
    range_min=0.02, range_max=4, range_resolution=0.003, max_incidence=25, rate=16, bias_rel=0.01,
)  # fmt: skip

model = spec.compile()
data = mujoco.MjData(model)
data.ctrl[:] = 0.4
for _ in range(4):
    mujoco.mj_step(model, data, 250)
    left, right = (data.sensor(f"{side}_encoder").data[1] for side in ("left", "right"))
    travelled = (left + right) / 2 / 360 * 2 * math.pi * 0.04
    print(
        f"t = {data.time:.1f} s | codeurs {left:.0f} et {right:.0f} -> {travelled:.3f} m estimés, "
        f"{data.body('base').xpos[0]:.3f} m réels, déviation {1000 * data.body('base').xpos[1]:.0f} mm | ultrasons {data.sensor('ultrasonic').data[0]:.3f} m"
    )
