import mujoco
import numpy as np
import pytest

XML = """
<mujoco>
  <option timestep="{timestep}" gravity="0 0 0"/>
  <extension><plugin plugin="robot_devices.dc_encoder"><instance name="motor">{config}</instance></plugin></extension>
  <worldbody><body><joint name="j" axis="0 0 1" armature="{armature}"/><geom type="cylinder" size="0.03 0.01" mass="0.1"/></body></worldbody>
  <actuator><plugin name="motor" instance="motor" joint="j"/></actuator>
  <sensor><plugin name="encoder" instance="motor"/></sensor>
</mujoco>"""


def make(load, timestep=0.002, armature=1e-4, **config):
    keys = "".join(f'<config key="{k}" value="{v}"/>' for k, v in config.items())
    return load(XML.format(timestep=timestep, armature=armature, config=keys))


@pytest.mark.parametrize("direction", [1, -1])
def test_exact_pulse_count(load, direction):
    model, data = make(load, pulses_per_revolution=11, encoder_ratio=30)
    data.ctrl[0] = direction * 0.7
    total = 0.0
    for _ in range(1500):
        mujoco.mj_step1(model, data)  # calcule les capteurs de position
        mujoco.mj_step2(model, data)
        total += data.sensordata[0]
    # Le capteur correspond à la position au début du dernier pas
    turns = (data.qpos[0] - data.qvel[0] * model.opt.timestep) / (2 * np.pi)
    assert abs(turns) > 5
    assert data.sensordata[1] == round(turns * 330)
    assert total == data.sensordata[1]


def test_kinematic_turns(load):
    """Rotation imposée : n impulsions par tour exactement"""
    model, data = make(load, pulses_per_revolution=20)
    for k in range(1, 1001):
        data.qpos[0] = 0 if k == 1 else 2 * np.pi * 3 * (k - 1) / 999
        data.qvel[0] = 0
        mujoco.mj_step(model, data)
    assert data.sensordata[1] == 60


def test_single_channel_ignores_direction(load):
    for channels, expected in ((1, 40), (2, 0)):
        model, data = make(load, pulses_per_revolution=20, channels=channels)
        for turn in np.concatenate([np.linspace(0, 1, 200), np.linspace(1, 0, 200)]):
            data.qpos[0], data.qvel[0] = 2 * np.pi * turn, 0
            mujoco.mj_step(model, data)
        assert data.sensordata[1] == expected


@pytest.mark.parametrize("timestep", [0.0005, 0.002, 0.01])
def test_motor_speed_and_stall_torque(load, timestep):
    model, data = make(load, timestep=timestep, stall_torque=0.4, no_load_rpm=333)
    data.ctrl[0] = 1
    mujoco.mj_step(model, data, round(1 / timestep))
    assert data.qvel[0] == pytest.approx(333 * 2 * np.pi / 60, rel=0.01)
    model, data = make(load, timestep=timestep, armature=1e4, stall_torque=0.4, no_load_rpm=333)
    data.ctrl[0] = 1
    mujoco.mj_step(model, data, 200)
    assert data.actuator_force[0] == pytest.approx(0.4, rel=0.01)


def test_voltage_input(load):
    model, data = make(load, input="voltage", nominal_voltage=12, no_load_rpm=300)
    data.ctrl[0] = 6
    mujoco.mj_step(model, data, 1000)
    assert data.qvel[0] == pytest.approx(150 * 2 * np.pi / 60, rel=0.01)


def test_state_round_trip(load):
    """La restauration d'un état redonne exactement la même suite"""
    model, data = make(load, stall_torque=0.4)
    data.ctrl[0] = 0.5
    mujoco.mj_step(model, data, 200)
    size = mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION)
    state = np.empty(size)
    mujoco.mj_getState(model, data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_step(model, data, 100)
    other = mujoco.MjData(model)
    mujoco.mj_setState(model, other, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_step(model, other, 100)
    np.testing.assert_array_equal(data.qpos, other.qpos)
    np.testing.assert_array_equal(data.sensordata, other.sensordata)
