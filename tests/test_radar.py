import mujoco
import numpy as np
import pytest

XML = """
<mujoco>
  <option timestep="0.002" gravity="0 0 0"/>
  <extension><plugin plugin="robot_devices.radar"/></extension>
  <worldbody>
    <site name="radar"/>
    {objects}
  </worldbody>
  <sensor><plugin name="radar" plugin="robot_devices.radar" objtype="site" objname="radar">{config}</plugin></sensor>
</mujoco>"""


def ball(x, y, velocity_name):
    return (f'<body pos="{x} {y} 0"><joint name="{velocity_name}" type="slide" axis="1 0 0"/>'
            f'<geom type="sphere" size="0.15" mass="1"/></body>')


def make(load, objects, **config):
    keys = "".join(f'<config key="{k}" value="{v}"/>' for k, v in config.items())
    return load(XML.format(config=keys, objects=objects))


def test_targets_range_angle_velocity(load):
    objects = ball(2, 0, "a") + ball(4, 1.5, "b")
    model, data = make(load, objects, fov="80 20", rays="161 41", threshold=0, snr_ref=60)
    data.joint("a").qvel[0] = -1.0
    data.joint("b").qvel[0] = 2.0
    mujoco.mj_forward(model, data)
    count = int(data.sensordata[0])
    targets = data.sensordata[1:].reshape(-1, 5)[:count]
    assert count == 2
    near, far = targets[np.argsort(targets[:, 0])]
    assert near[0] == pytest.approx(1.85, abs=0.05)
    assert near[1] == pytest.approx(0, abs=0.02)
    assert near[3] == pytest.approx(-1.0, abs=0.05)  # approche : vitesse négative
    assert far[0] == pytest.approx(np.hypot(4, 1.5) - 0.15, abs=0.05)
    assert far[1] == pytest.approx(np.arctan2(1.5, 4), abs=0.03)
    assert far[3] == pytest.approx(2.0 * 4 / np.hypot(4, 1.5), abs=0.06)
    assert near[4] > far[4]  # plus proche : écho plus fort


def test_rotating_target_and_moving_radar_velocity(load):
    # Une plaque de face qui recule, vue par un radar qui avance : les vitesses s'ajoutent
    xml = XML.replace('<site name="radar"/>', '<body><joint name="r" type="slide" axis="1 0 0"/><geom size="0.01" mass="1" contype="0" conaffinity="0"/><site name="radar"/></body>')
    model, data = load(xml.format(config='<config key="max_targets" value="1"/><config key="snr_ref" value="60"/>', objects=ball(3, 0, "a")))
    data.joint("r").qvel[0], data.joint("a").qvel[0] = 1.5, 0.5
    mujoco.mj_forward(model, data)
    assert data.sensordata[4] == pytest.approx(-1.0, abs=0.05)


def test_doppler_folding(load):
    model, data = make(load, ball(3, 0, "a"), velocity_max=2, max_targets=1, snr_ref=60)
    data.joint("a").qvel[0] = 3.0
    mujoco.mj_forward(model, data)
    assert data.sensordata[4] == pytest.approx(-1.0, abs=0.05)


def test_min_velocity_removes_static_clutter(load):
    model, data = make(load, ball(3, 0, "a"), min_velocity=0.2, snr_ref=60)
    mujoco.mj_forward(model, data)
    assert data.sensordata[0] == 0
    model, data = make(load, ball(3, 0, "a"), min_velocity=0.2, snr_ref=60)
    data.joint("a").qvel[0] = 1.0
    mujoco.mj_forward(model, data)
    assert data.sensordata[0] == 1


def test_range_doppler_peak(load):
    model, data = make(load, ball(3, 0, "a"), output="range_doppler", range_max=5, range_resolution=0.1, snr_ref=60,
                       velocity_max=2, velocity_resolution=0.1)
    data.joint("a").qvel[0] = 1.0
    mujoco.mj_forward(model, data)
    grid = data.sensordata.reshape(50, 40)
    r, v = np.unravel_index(np.argmax(grid), grid.shape)
    assert (r + 0.5) * 0.1 == pytest.approx(2.85, abs=0.1)
    assert v * 0.1 - 2 == pytest.approx(1.0, abs=0.1)
    # Fond : bruit exponentiel de moyenne 1
    assert np.mean(10 ** (grid[:20] / 10)) == pytest.approx(1.0, abs=0.12)


HC_SR04 = dict(output="nearest", fov="30 30", rays="31 31", range_min=0.02, range_max=4, range_resolution=0.003,
               max_incidence=25, rate=16)


def test_nearest_returns_shortest_distance(load):
    objects = '<geom type="box" pos="2 0 0" size="0.1 1 1"/><geom type="sphere" pos="1 0.1 0" size="0.1"/>'
    model, data = make(load, objects, **HC_SR04)
    mujoco.mj_forward(model, data)
    assert data.sensordata.shape == (1,)
    assert data.sensordata[0] == pytest.approx(np.hypot(1, 0.1) - 0.1, abs=0.005)


def test_nearest_without_echo(load):
    model, data = make(load, "", **HC_SR04)
    mujoco.mj_forward(model, data)
    assert data.sensordata[0] == -1
    # Une plaque inclinée à 60° renvoie les ultrasons ailleurs
    model, data = make(load, '<geom type="box" pos="1 0 0" size="0.01 1 1" euler="0 0 60"/>', **HC_SR04)
    mujoco.mj_forward(model, data)
    assert data.sensordata[0] == -1


def test_value_is_held_between_samples(load):
    model, data = make(load, ball(3, 0, "a"), **HC_SR04)
    data.joint("a").qvel[0] = -1.0
    values = []
    for _ in range(100):
        mujoco.mj_step(model, data)
        values.append(data.sensordata[0])
    assert len(np.unique(values)) == 4  # 0,2 s à 16 Hz
