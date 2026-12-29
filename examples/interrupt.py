"""Compter les impulsions d'un codeur par interruption, comme sur un Arduino, et arrêter la roue après trois tours"""

import mujoco

import mujoco_robot_devices as devices

PULSES_PER_TURN = 20

spec = mujoco.MjSpec()
wheel = spec.worldbody.add_body(name="wheel")
wheel.add_joint(name="wheel", axis=[0, 1, 0], armature=1e-4)
wheel.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.03, 0.01, 0], mass=0.1)
devices.add_dc_encoder(spec, "motor", joint="wheel", no_load_rpm=300, pulses_per_revolution=PULSES_PER_TURN)
model = spec.compile()
data = mujoco.MjData(model)

count = 0
last_time = 0.0
speed = 0.0  # tr/min


def on_pulse(pulse: devices.Pulse) -> None:
    global count, last_time, speed
    count += pulse.direction
    speed = pulse.direction * 60 / PULSES_PER_TURN / (pulse.time - last_time)
    last_time = pulse.time
    if count == 3 * PULSES_PER_TURN:
        data.actuator("motor").ctrl = 0
        print(f"t = {pulse.time:.4f} s : {count} impulsions, {speed:.0f} tr/min, arrêt du moteur")


devices.attach_interrupt(data, "motor", on_pulse)
data.actuator("motor").ctrl = 0.5
mujoco.mj_step(model, data, 2000)  # aucune boucle : on_pulse s'exécute pendant cet appel
print(f"position finale : {data.joint('wheel').qpos[0] / 6.283185:.2f} tours")
