"""Écarts de fabrication des moteurs et incertitude des capteurs"""

import mujoco
import numpy as np
import pytest

import mujoco_robot_devices as devices

STEP = 2 * np.pi / 200


def motors(add, count, armature=1e-4, **config):
    """Modèle avec `count` moteurs identiques, au nom près, chacun sur sa propre articulation"""
    spec = mujoco.MjSpec()
    spec.option.gravity = [0, 0, 0]
    for i in range(count):
        body = spec.worldbody.add_body(pos=[i, 0, 0])
        body.add_joint(name=f"j{i}", axis=[0, 0, 1], armature=armature)
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.02, 0.005, 0], mass=0.05)
        extra = {} if add is devices.add_servo else {"sensor": f"s{i}"}
        add(spec, f"m{i}", f"j{i}", **extra, **config)
    model = spec.compile()
    return model, mujoco.MjData(model)


def sensors(add, count, **config):
    """Modèle avec `count` capteurs identiques, au nom près, à 2 m d'un mur"""
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 5, 5], pos=[2.1, 0, 0])
    spec.worldbody.add_site(name="site")
    for i in range(count):
        add(spec, f"s{i}", "site", **config)
    model = spec.compile()
    return model, mujoco.MjData(model)


def test_identical_dc_motors_run_at_slightly_different_speeds():
    nominal = 300 * 2 * np.pi / 60

    def speeds(seed, tolerance=0.05):
        model, data = motors(devices.add_dc_encoder, 100, no_load_rpm=300, tolerance=tolerance, seed=seed)
        data.ctrl[:] = 1
        mujoco.mj_step(model, data, 1000)
        return data.qvel / nominal - 1

    first = speeds(0)
    assert np.abs(first).max() < 0.051
    assert first.std() == pytest.approx(0.05 * 0.44, rel=0.25)  # loi normale tronquée à deux écarts-types
    assert abs(first.mean()) < 0.01
    np.testing.assert_array_equal(first, speeds(0))  # toujours les mêmes moteurs
    assert np.abs(first - speeds(1)).max() > 0.02  # une autre graine donne d'autres moteurs
    np.testing.assert_allclose(speeds(0, tolerance=0), 0, atol=0.002)


def test_motor_keeps_its_character_when_others_are_added():
    results = []
    for count in (1, 5):
        model, data = motors(devices.add_dc_encoder, count, tolerance=0.1)
        data.ctrl[:] = 1
        mujoco.mj_step(model, data, 500)
        results.append(data.qvel[0])
    assert results[0] == pytest.approx(results[1], rel=1e-9)


def test_stall_torque_tolerance():
    model, data = motors(devices.add_dc_encoder, 50, armature=1e4, stall_torque=0.4, tolerance=0.1)
    data.ctrl[:] = 1
    mujoco.mj_step(model, data, 100)
    error = data.actuator_force / 0.4 - 1
    assert 0.02 < error.std() < 0.07
    assert np.abs(error).max() < 0.101


def test_encoder_pulses_are_irregular_but_never_lost():
    model, data = motors(devices.add_dc_encoder, 1, pulses_per_revolution=11, pulse_error=0.2)
    mujoco.mj_step(model, data)  # fixe l'origine du codeur
    edges = []
    turns = np.linspace(0, 3, 6001)
    for turn in turns:
        data.qpos[0] = 2 * np.pi * turn
        mujoco.mj_forward(model, data)
        total = data.sensordata[1]
        while len(edges) < total:
            edges.append(turn * 11)
    assert len(edges) == 33
    offsets = np.array(edges) - (np.arange(33) + 0.5)
    assert 0.03 < offsets.std() < 0.2
    assert np.abs(offsets).max() < 0.2 + 0.01
    # Le motif vient du codeur : il se répète à chaque tour, dans les deux sens
    np.testing.assert_allclose(offsets[:11], offsets[11:22], atol=0.01)
    np.testing.assert_allclose(offsets[:11], offsets[22:], atol=0.01)
    for turn in (1, 0, -1, -2):
        data.qpos[0] = 2 * np.pi * turn
        mujoco.mj_forward(model, data)
        assert data.sensordata[1] == 11 * turn


def test_pulses_accumulate_exactly_during_simulation():
    model, data = motors(devices.add_dc_encoder, 1, pulses_per_revolution=11, encoder_ratio=30, pulse_error=0.45)
    data.ctrl[0] = 1
    counted = 0.0
    for k in range(2000):
        data.ctrl[0] = 1 if k < 1200 else -1
        mujoco.mj_step1(model, data)
        mujoco.mj_step2(model, data)
        counted += data.sensordata[0]
    assert counted == data.sensordata[1]
    position = (data.qpos[0] - data.qvel[0] * model.opt.timestep) / (2 * np.pi) * 330
    assert abs(counted - position) < 1


def test_servo_angle_error():
    def reached(command, **config):
        model, data = motors(devices.add_servo, 60, armature=1e-5, unit="deg", deadband=0, **config)
        data.ctrl[:] = command
        mujoco.mj_step(model, data, 1000)
        return np.degrees(data.qpos) - command

    errors = {command: reached(command, angle_error=2) for command in (-90, 0, 45)}
    for error in errors.values():
        assert np.abs(error).max() < 2.01
        assert 0.2 < error.std() < 1.2
    # Erreur de réglage du servo : reproductible, et qui varie doucement avec l'angle
    np.testing.assert_array_equal(errors[45], reached(45, angle_error=2))
    np.testing.assert_allclose(errors[45], errors[0] + (errors[0] - errors[-90]) / 2, atol=0.02)
    np.testing.assert_allclose(reached(45), 0, atol=0.01)


def test_servo_speed_tolerance():
    model, data = motors(devices.add_servo, 40, armature=1e-5, unit="deg", time_60deg=0.15, tolerance=0.1, update_rate=0)
    data.ctrl[:] = 90
    mujoco.mj_step(model, data, 50)
    speed = np.degrees(data.qvel) / 400 - 1
    assert np.abs(speed).max() < 0.11
    assert speed.std() > 0.02


def test_stepper_errors_do_not_accumulate():
    config = dict(armature=5.4e-6, max_speed=400, acceleration=2000, damping_ratio=0.4)
    model, data = motors(devices.add_stepper, 1, step_error=0.05, **config)
    errors = []
    for target in (*range(1, 31), 200, 400, 800, 801):
        data.ctrl[0] = target
        mujoco.mj_step(model, data, 1500 if target >= 200 else 150)
        errors.append(data.qpos[0] / STEP - target)
        assert data.sensordata[2] == 0
    steps, turns = np.array(errors[:30]), errors[30:33]
    assert np.abs(errors).max() < 0.051
    assert 0.01 < steps.std() < 0.04
    np.testing.assert_allclose(turns, 0, atol=0.002)  # un tour complet est toujours exact
    assert errors[33] == pytest.approx(errors[0], abs=0.002)


def test_stepper_microsteps_and_torque_tolerance():
    model, data = motors(
        devices.add_stepper, 30, armature=5.4e-6, microsteps=16, step_error=0.05, max_speed=6400,
        acceleration=32000, damping_ratio=0.4,
    )  # fmt: skip
    data.ctrl[:] = 16 * 37 + 8
    mujoco.mj_step(model, data, 1000)
    error = data.qpos / STEP - 37.5
    assert np.abs(error).max() < 0.051
    assert error.std() > 0.005
    # Même surcharge pour tous : seuls les moteurs les plus faibles décrochent
    model, data = motors(devices.add_stepper, 60, armature=5.4e-6, holding_torque=0.4, tolerance=0.1)
    for k in range(2000):
        data.qfrc_applied[:] = 0.4 * min(1, k / 1500)
        mujoco.mj_step(model, data)
    slipped = np.abs(data.qpos) > 1.5 * STEP
    assert 10 < slipped.sum() < 50


SUCTION = """
<mujoco>
  <extension><plugin plugin="robot_devices.suction"><instance name="pump">{config}<config key="leak" value="0"/></instance></plugin></extension>
  <worldbody>
    <geom type="plane" size="1 1 0.1"/>
    <body pos="0 0 0.001"><site name="cup" quat="0 1 0 0"/><geom type="sphere" size="0.001" pos="0 0 1" mass="1"/></body>
  </worldbody>
  <actuator><plugin name="pump" instance="pump" site="cup"/></actuator>
  <sensor><plugin name="vacuum" instance="pump"/></sensor>
</mujoco>"""


def vacuum_samples(load, **config):
    model, data = load(SUCTION.format(config="".join(f'<config key="{k}" value="{v}"/>' for k, v in config.items())))
    data.ctrl[0] = 1
    mujoco.mj_step(model, data, 2000)
    samples = []
    for _ in range(3000):
        mujoco.mj_step(model, data)
        samples.append(data.sensordata.copy())
    return np.array(samples)


def test_vacuum_measurement_error(load):
    exact, noisy = vacuum_samples(load), vacuum_samples(load, vacuum_bias=1700, vacuum_noise=200)
    assert exact[:, 0].std() < 1
    assert noisy[:, 0].std() == pytest.approx(200, rel=0.05)
    assert 20 < abs(noisy[:, 0].mean() - exact[:, 0].mean()) < 1700
    # Le défaut est dans la mesure, pas dans le vide réel
    np.testing.assert_array_equal(noisy[:, 1:], exact[:, 1:])


def test_pump_tolerance(load):
    vacuums = np.array([vacuum_samples(load, tolerance=0.1, seed=seed)[-1, 0] for seed in range(8)]) / 60000 - 1
    assert np.abs(vacuums).max() < 0.101
    assert vacuums.std() > 0.01


def test_lidar_bias_is_constant_and_noise_is_not():
    config = dict(samples=1, horizontal_fov=0, mode="snapshot", rate=500)
    model, data = sensors(devices.add_lidar, 40, bias_abs=0.045, noise_abs=0.01, **config)
    scans = []
    for _ in range(400):
        mujoco.mj_step(model, data)
        scans.append(data.sensordata - 2)
    scans = np.array(scans)
    bias = scans.mean(axis=0)
    assert np.abs(bias).max() < 0.045 + 0.003
    assert bias.std() == pytest.approx(0.045 * 0.44, rel=0.35)
    np.testing.assert_allclose(scans.std(axis=0), 0.01, rtol=0.2)
    # Deux capteurs identiques n'ont pas le même bruit
    assert abs(np.corrcoef(scans[:, 0], scans[:, 1])[0, 1]) < 0.2
    model, data = sensors(devices.add_lidar, 40, bias_rel=0.01, **config)
    mujoco.mj_forward(model, data)
    assert np.abs(data.sensordata / 2 - 1).max() < 0.01
    assert (data.sensordata / 2 - 1).std() > 0.002


def test_ultrasonic_bias():
    config = dict(output="nearest", fov=(5, 5), rays=(5, 5), range_resolution=0.0001)
    model, data = sensors(devices.add_radar, 40, bias_rel=0.02, bias_abs=0.003, **config)
    mujoco.mj_forward(model, data)
    error = data.sensordata - 2
    assert np.abs(error).max() < 2 * 0.02 + 0.003 + 0.001
    assert error.std() > 0.01


def test_radar_targets_use_the_biased_range():
    model, data = sensors(devices.add_radar, 10, output="targets", fov=(5, 5), rays=(5, 5), threshold=0, bias_abs=0.2)
    mujoco.mj_forward(model, data)
    ranges = np.array([data.sensor(f"s{i}").data[1] for i in range(10)])
    assert 0.02 < ranges.std() < 0.2
    assert np.abs(ranges - 2).max() < 0.21


@pytest.mark.parametrize(
    "add, config",
    [
        (devices.add_dc_encoder, {"tolerance": -0.1}),
        (devices.add_dc_encoder, {"pulse_error": 0.6}),
        (devices.add_servo, {"tolerance": 1.5}),
        (devices.add_stepper, {"step_error": 1}),
    ],
)
def test_invalid_errors_are_rejected(add, config):
    with pytest.raises(Exception):
        motors(add, 1, **config)
