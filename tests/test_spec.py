import mujoco
import numpy as np
import pytest

import mujoco_robot_devices as devices

DEVICES = {
    "lidar": (lambda spec: devices.add_lidar(spec, "device", "site", samples=8, mode="snapshot"), 8),
    "radar": (lambda spec: devices.add_radar(spec, "device", "site", output="nearest", fov=(30, 30)), 1),
    "suction": (lambda spec: devices.add_suction_cup(spec, "device", "site", sensor="s", max_vacuum=40000), 3),
    "servo": (lambda spec: devices.add_servo(spec, "device", "joint", unit="deg"), 0),
    "stepper": (lambda spec: devices.add_stepper(spec, "device", "joint", sensor="s", microsteps=16), 3),
    "dc_encoder": (lambda spec: devices.add_dc_encoder(spec, "device", "joint", sensor="s", channels=1), 2),
}


def robot() -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="arm")
    body.add_joint(name="joint", axis=[0, 0, 1])
    body.add_geom(size=[0.05, 0, 0], pos=[0.1, 0, 0])
    body.add_site(name="site")
    return spec


@pytest.mark.parametrize("device", DEVICES)
def test_every_device_compiles_and_runs(device):
    add, size = DEVICES[device]
    spec = robot()
    add(spec)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data, 10)
    assert model.nplugin == 1
    assert model.nsensordata == size
    assert np.all(np.isfinite(data.qpos))


@pytest.mark.parametrize("device", DEVICES)
def test_robot_with_device_can_be_attached_twice(device):
    """Deux robots identiques dans la même scène, comme avec `spec.attach` et des préfixes"""
    add, size = DEVICES[device]
    scene = mujoco.MjSpec()
    for prefix in ("a_", "b_"):
        child = robot()
        add(child)
        scene.attach(child, prefix=prefix, frame=scene.worldbody.add_frame(pos=[0, 0, 1 if prefix == "a_" else 2]))
    model = scene.compile()
    assert model.nplugin == 2
    assert model.nsensordata == 2 * size
    mujoco.mj_step(model, mujoco.MjData(model), 10)


def test_xml_round_trip():
    """Le modèle exporté en MJCF se comporte comme celui du MjSpec"""
    spec = robot()
    devices.add_stepper(spec, "motor", "joint", sensor="steps", microsteps=16)
    models = [spec.compile(), mujoco.MjModel.from_xml_string(spec.to_xml())]
    results = []
    for model in models:
        data = mujoco.MjData(model)
        data.ctrl[0] = 500
        mujoco.mj_step(model, data, 300)
        results.append(data.sensordata.copy())
    np.testing.assert_allclose(results[0], results[1])
    assert results[0][0] != 0


def test_unknown_key_is_rejected():
    spec = robot()
    devices.add_servo(spec, "motor", "joint", wrong_key=1)
    with pytest.raises(ValueError):
        spec.compile()
