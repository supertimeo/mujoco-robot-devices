import mujoco
import numpy as np
import pytest

XML = """
<mujoco>
  <option timestep="{timestep}" gravity="0 0 {gravity}"/>
  <extension><plugin plugin="robot_devices.servo"/></extension>
  <worldbody><body><joint name="j" axis="0 1 0" armature="1e-5" damping="{damping}"/><geom type="capsule" fromto="0 0 0 {length} 0 0" size="0.005" mass="{mass}"/></body></worldbody>
  <actuator><plugin name="servo" plugin="robot_devices.servo" joint="j">{config}</plugin></actuator>
</mujoco>"""


def make(load, timestep=0.002, gravity=0.0, mass=0.005, length=0.05, damping=0, **config):
    keys = "".join(f'<config key="{k}" value="{v}"/>' for k, v in {"unit": "deg", **config}.items())
    return load(XML.format(timestep=timestep, gravity=gravity, mass=mass, length=length, damping=damping, config=keys))


def angle(data):
    return np.degrees(data.qpos[0])


@pytest.mark.parametrize("timestep", [0.0005, 0.002, 0.005])
def test_speed_matches_datasheet(load, timestep):
    model, data = make(load, timestep=timestep, range="-90 90", stall_torque=1, time_60deg=0.15, update_rate=0)
    data.ctrl[0] = 90
    times = {}
    while data.time < 1:
        mujoco.mj_step(model, data)
        for mark in (10, 70):
            if angle(data) >= mark:
                times.setdefault(mark, data.time)
    assert times[70] - times[10] == pytest.approx(0.15, abs=0.006 + timestep)
    assert angle(data) == pytest.approx(90, abs=0.3)
    assert abs(data.qvel[0]) < 1e-3


def test_units_and_range(load):
    for unit, command in (("deg", 45), ("rad", np.radians(45)), ("us", 2000)):
        model, data = make(load, unit=unit)
        data.ctrl[0] = command
        mujoco.mj_step(model, data, 500)
        assert angle(data) == pytest.approx(45, abs=0.3)
    model, data = make(load)
    data.ctrl[0] = 170
    mujoco.mj_step(model, data, 1000)
    assert angle(data) == pytest.approx(90, abs=0.3)


def test_deadband(load):
    model, data = make(load, deadband=4)
    data.ctrl[0] = 1.9
    mujoco.mj_step(model, data, 500)
    assert angle(data) == pytest.approx(0, abs=1e-6)
    data.ctrl[0] = 10
    mujoco.mj_step(model, data, 500)
    assert angle(data) == pytest.approx(8, abs=0.3)


def test_stall_torque_limit(load):
    # Bras de 0,1 m à l'horizontale : couple de pesanteur m g l / 2
    for ratio, holds in ((0.8, True), (1.2, False)):
        mass = ratio * 0.2 / (9.81 * 0.05)
        model, data = make(load, gravity=-9.81, mass=mass, length=0.1, stall_torque=0.2)
        data.ctrl[0] = -40  # vers le haut (axe Y)
        mujoco.mj_step(model, data, 1500)
        assert (angle(data) < -20) == holds


def test_resolution_and_command_rate(load):
    model, data = make(load, resolution=5, deadband=0)
    data.ctrl[0] = 12
    mujoco.mj_step(model, data, 500)
    assert angle(data) == pytest.approx(10, abs=0.2)
    model, data = make(load, update_rate=50)
    mujoco.mj_step(model, data, 1)
    data.ctrl[0] = 30
    mujoco.mj_step(model, data, 8)
    assert angle(data) == pytest.approx(0, abs=1e-6)  # trame suivante à 20 ms
    mujoco.mj_step(model, data, 300)
    assert angle(data) == pytest.approx(30, abs=0.3)


def test_backlash_hunting(load):
    """Avec du jeu, un servo non freiné cherche sa position dans la limite du jeu ; un frottement l'arrête"""
    amplitude = {}
    for backlash, friction in ((0, 0), (3, 0), (3, 0.01)):
        model, data = make(load, backlash=backlash, deadband=0.2, damping=2e-4)
        model.dof_frictionloss[0] = friction
        data.ctrl[0] = 20
        mujoco.mj_step(model, data, 1000)
        angles = []
        for _ in range(1000):
            mujoco.mj_step(model, data)
            angles.append(angle(data))
        assert np.max(np.abs(np.array(angles) - 20)) < 0.2 + 3 / 2
        amplitude[backlash, friction] = np.ptp(angles)
    assert amplitude[0, 0] < 0.01
    assert amplitude[3, 0] > 1
    assert amplitude[3, 0.01] < 0.1
