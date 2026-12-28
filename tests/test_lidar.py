import mujoco
import numpy as np
import pytest

XML = """
<mujoco>
  <option timestep="0.002"/>
  <extension><plugin plugin="robot_devices.lidar"/></extension>
  <worldbody>
    <geom name="wall_x" type="box" pos="2.1 0 0" size="0.1 5 5" rgba="{gray} {gray} {gray} 1"/>
    <geom name="wall_y" type="box" pos="0 3.1 0" size="5 0.1 5" rgba="1 1 1 1"/>
    <body name="robot"><freejoint/><geom type="sphere" size="0.05" mass="1"/><site name="lidar"/></body>
  </worldbody>
  <sensor><plugin name="lidar" plugin="robot_devices.lidar" objtype="site" objname="lidar">{config}</plugin></sensor>
</mujoco>"""


def make(load, gray=1.0, **config):
    keys = "".join(f'<config key="{k}" value="{v}"/>' for k, v in config.items())
    model, data = load(XML.format(config=keys, gray=gray))
    model.opt.gravity[:] = 0
    return model, data


def test_distances_match_geometry(load):
    model, data = make(load, samples=360, mode="snapshot", range_max=10)
    mujoco.mj_forward(model, data)
    azimuth = np.radians(np.arange(360))
    with np.errstate(divide="ignore"):
        to_x = np.where(np.cos(azimuth) > 1e-9, 2.0 / np.cos(azimuth), np.inf)
        to_y = np.where(np.sin(azimuth) > 1e-9, 3.0 / np.sin(azimuth), np.inf)
    # Les murs font 10 m de long : on ne compare que les rayons qui les touchent loin de leurs bords
    expected = np.minimum(np.where(np.abs(np.tan(azimuth) * 2) < 4.9, to_x, np.inf),
                          np.where(np.abs(3 / np.where(np.sin(azimuth) == 0, 1e-9, np.tan(azimuth))) < 4.9, to_y, np.inf))
    hit = np.isfinite(expected)
    assert hit.sum() > 150
    np.testing.assert_allclose(data.sensordata[hit], expected[hit], atol=1e-6)


def test_channels_and_field_of_view(load):
    model, data = make(load, channels=3, vertical_fov="-10 10", samples=5, horizontal_fov=40, mode="snapshot")
    mujoco.mj_forward(model, data)
    scan = data.sensordata.reshape(3, 5)
    elevation, azimuth = np.radians([-10, 0, 10])[:, None], np.radians([-20, -10, 0, 10, 20])[None]
    np.testing.assert_allclose(scan, 2 / (np.cos(elevation) * np.cos(azimuth)), atol=1e-6)


def test_rolling_scan_fills_progressively(load):
    model, data = make(load, samples=360, rate=10, horizontal_fov=60)
    mujoco.mj_step(model, data, 25)  # 0,05 s : un demi-tour de capteur
    assert np.count_nonzero(data.sensordata > 0) == pytest.approx(180, abs=8)
    mujoco.mj_step(model, data, 26)
    assert np.all(data.sensordata > 0)


def test_noise_statistics_and_dropout(load):
    model, data = make(load, samples=20000, horizontal_fov=1, mode="snapshot", noise_abs=0.03, noise_rel=0.02, dropout=0.1)
    mujoco.mj_forward(model, data)
    values = data.sensordata[data.sensordata > 0]
    assert len(values) / 20000 == pytest.approx(0.9, abs=0.01)
    assert values.mean() == pytest.approx(2.0, abs=0.002)
    assert values.std() == pytest.approx(np.hypot(0.03, 0.04), rel=0.03)


def test_same_seed_same_scan(load):
    scans = []
    for seed in (1, 1, 2):
        model, data = make(load, noise_abs=0.01, seed=seed)
        mujoco.mj_step(model, data, 100)
        scans.append(data.sensordata.copy())
    np.testing.assert_array_equal(scans[0], scans[1])
    assert not np.array_equal(scans[0], scans[2])


def test_dark_surface_is_seen_less_far(load):
    config = dict(samples=1, horizontal_fov=0, mode="snapshot", range_dark=1.5, output="distance intensity")
    for gray, visible in ((1.0, True), (0.1, False)):
        model, data = make(load, gray=gray, **config)
        mujoco.mj_forward(model, data)
        assert (data.sensordata[0] > 0) == visible
    model, data = make(load, gray=0.5, **config)
    mujoco.mj_forward(model, data)
    assert data.sensordata[1] == pytest.approx(0.5, abs=1e-6)


@pytest.mark.parametrize("config", [{"samples": 0}, {"samples": "abc"}, {"mode": "wrong"}, {"range_min": 5, "range_max": 1}, {"unknown": 1}])
def test_invalid_config_is_rejected(load, config):
    with pytest.raises(Exception):
        make(load, **config)
