import mujoco
import numpy as np
import pytest

XML = """
<mujoco>
  <option timestep="{timestep}" gravity="0 0 0"/>
  <extension><plugin plugin="robot_devices.stepper"><instance name="motor">{config}</instance></plugin></extension>
  <worldbody><body><joint name="j" axis="0 0 1" armature="5.4e-6" frictionloss="{friction}"/>
    <geom type="cylinder" size="0.02 0.005" mass="0.05"/></body></worldbody>
  <actuator><plugin name="motor" instance="motor" joint="j"/></actuator>
  <sensor><plugin name="steps" instance="motor"/></sensor>
</mujoco>"""
STEP = 2 * np.pi / 200


def make(load, timestep=0.002, friction=0.002, **config):
    keys = "".join(f'<config key="{k}" value="{v}"/>' for k, v in config.items())
    return load(XML.format(timestep=timestep, friction=friction, config=keys))


@pytest.mark.parametrize("timestep", [0.0005, 0.002, 0.004])
@pytest.mark.parametrize("microsteps", [1, 16])
def test_exact_position_without_overload(load, timestep, microsteps):
    model, data = make(load, timestep, microsteps=microsteps, max_speed=800 * microsteps, acceleration=4000 * microsteps)
    data.ctrl[0] = 600 * microsteps
    mujoco.mj_step(model, data, round(1.5 / timestep))
    assert data.qpos[0] / STEP == pytest.approx(600, abs=0.15)
    data.ctrl[0] = -100 * microsteps
    mujoco.mj_step(model, data, round(1.8 / timestep))
    assert data.qpos[0] / STEP == pytest.approx(-100, abs=0.15)
    assert data.sensordata[2] == 0


def test_overload_loses_multiples_of_four_steps(load):
    model, data = make(load, holding_torque=0.4, max_speed=400, acceleration=2000)
    data.ctrl[0] = 400
    mujoco.mj_step(model, data, 200)
    data.qfrc_applied[0] = -0.7  # surcharge brève
    mujoco.mj_step(model, data, 20)
    data.qfrc_applied[0] = 0
    mujoco.mj_step(model, data, 1500)
    lost = 400 - data.qpos[0] / STEP
    assert lost > 3.5
    assert lost / 4 == pytest.approx(round(lost / 4), abs=0.05)
    assert data.sensordata[2] == 4 * round(lost / 4)


def test_holding_torque(load):
    for torque, holds in ((0.38, True), (0.42, False)):
        model, data = make(load, friction=0, holding_torque=0.4)
        for k in range(2000):
            data.qfrc_applied[0] = torque * min(1, k / 1500)
            mujoco.mj_step(model, data)
        assert (abs(data.qpos[0]) < 1.01 * STEP) == holds


def test_full_steps_resonate_when_underdamped(load):
    """Un pas entier excite la résonance du rotor : sans amortissement suffisant, des pas sont perdus"""
    lost = []
    for ratio in (0.01, 0.4):
        model, data = make(load, damping_ratio=ratio, max_speed=800, acceleration=4000)
        data.ctrl[0] = 600
        mujoco.mj_step(model, data, 1000)
        lost.append(data.sensordata[2])
    assert lost[0] != 0
    assert lost[1] == 0


def test_too_fast_start_stalls(load):
    model, data = make(load, input="velocity")
    data.ctrl[0] = 5000  # 25 tr/s sans rampe
    mujoco.mj_step(model, data, 1000)
    data.ctrl[0] = 0
    mujoco.mj_step(model, data, 500)
    assert data.sensordata[2] > 5000


def test_torque_drops_with_speed(load):
    results = []
    for corner in (0, 1):
        model, data = make(load, input="velocity", microsteps=16, acceleration=32000, corner_speed=corner, friction=0.15)
        data.ctrl[0] = 12800  # 4 tr/s : le couple restant est d'environ un quart
        mujoco.mj_step(model, data, 1500)
        results.append(data.sensordata[2])
    assert results[0] == 0
    assert results[1] > 100


def test_origin_is_power_on_position(load):
    model, data = make(load, max_speed=100)
    data.qpos[0] = 0.5
    data.ctrl[0] = 10
    mujoco.mj_step(model, data, 1000)
    assert (data.qpos[0] - 0.5) / STEP == pytest.approx(10, abs=0.1)
