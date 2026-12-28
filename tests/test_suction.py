import math

import mujoco
import numpy as np
import pytest

VACUUM, DIAMETER = 50000, 0.03
FORCE = VACUUM * math.pi * DIAMETER**2 / 4  # environ 35 N

XML = """
<mujoco>
  <option timestep="0.002"/>
  <extension><plugin plugin="robot_devices.suction"><instance name="pump">
    <config key="diameter" value="{diameter}"/><config key="max_vacuum" value="{vacuum}"/>{config}
  </instance></plugin></extension>
  <worldbody>
    <body name="arm" pos="0 0 0.3">
      <geom type="cylinder" size="0.015 0.01" condim="4"/>
      <site name="cup" pos="0 0 -0.01" quat="0 1 0 0"/>
    </body>
    <body name="box" pos="{offset} 0 0.2599"><freejoint/><geom type="box" size="0.03 0.03 0.03" mass="{mass}"/></body>
    <geom type="plane" size="1 1 0.1"/>
  </worldbody>
  <actuator><plugin name="pump" instance="pump" site="cup" ctrlrange="-1 1"/></actuator>
  <sensor><plugin name="vacuum" instance="pump"/></sensor>
</mujoco>"""


def make(load, mass=1.0, offset=0.0, config=""):
    model, data = load(XML.format(diameter=DIAMETER, vacuum=VACUUM, mass=mass, offset=offset, config=config))
    data.ctrl[0] = 1
    return model, data


def grab(model, data):
    """Établit le vide sans pesanteur, puis rétablit la pesanteur progressivement"""
    model.opt.gravity[2] = 0
    mujoco.mj_step(model, data, 1000)
    for k in range(1000):
        model.opt.gravity[2] = -9.81 * (k + 1) / 1000
        mujoco.mj_step(model, data)
    mujoco.mj_step(model, data, 500)
    return data.body("box").xpos[2] > 0.25


@pytest.mark.parametrize("ratio, held", [(0.5, True), (0.95, True), (1.03, False), (1.5, False)])
def test_holds_up_to_theoretical_force(load, ratio, held):
    model, data = make(load, mass=ratio * FORCE / 9.81, config='<config key="leak" value="0"/>')
    assert grab(model, data) == held


def test_sensor_reports_vacuum_seal_force(load):
    model, data = make(load, config='<config key="leak" value="0"/>')
    grab(model, data)
    vacuum, seal, force = data.sensordata
    assert vacuum == pytest.approx(VACUUM, rel=0.01)
    assert seal == 1
    assert force == pytest.approx(FORCE, rel=0.01)


def test_pump_time_constant(load):
    # 5 L/min et 100 mL : constante de temps V * Pmax / (Patm * Q)
    model, data = make(load, config='<config key="leak" value="0"/><config key="volume" value="100"/><config key="flow" value="5"/>')
    model.opt.gravity[2] = 0
    tau = 100e-6 * VACUUM / (101325 * 5e-3 / 60)
    mujoco.mj_step(model, data, round(tau / 0.002))
    assert data.sensordata[0] == pytest.approx(VACUUM * (1 - math.exp(-1)), rel=0.02)


def test_half_power_gives_half_vacuum_and_valve_releases(load):
    model, data = make(load, mass=0.2, config='<config key="leak" value="0"/>')
    data.ctrl[0] = 0.5
    grab(model, data)
    # Sans fuite, le vide déjà établi reste : la pompe à mi-puissance n'atteint que la moitié
    assert data.sensordata[0] == pytest.approx(VACUUM / 2, rel=0.01)
    data.ctrl[0] = 0
    mujoco.mj_step(model, data, 500)
    assert data.body("box").xpos[2] > 0.25  # pompe coupée, vide conservé
    data.ctrl[0] = -1
    mujoco.mj_step(model, data, 500)
    assert data.body("box").xpos[2] < 0.1


def test_leak_releases_after_pump_stops(load):
    model, data = make(load, mass=1.0, config='<config key="leak" value="0.5"/>')
    assert grab(model, data)
    data.ctrl[0] = 0
    mujoco.mj_step(model, data, 3000)
    assert data.body("box").xpos[2] < 0.1


def test_partial_contact_leaks(load):
    model, data = make(load, mass=0.05, offset=0.035)
    model.opt.gravity[2] = 0
    mujoco.mj_step(model, data, 5)
    assert 0 < data.sensordata[1] < 1
    model, data = make(load, mass=0.5, offset=0.035)
    assert not grab(model, data)


def test_force_is_internal(load):
    """Action et réaction : la quantité de mouvement totale est conservée"""
    xml = XML.replace('<body name="arm" pos="0 0 0.3">', '<body name="arm" pos="0 0 0.3"><freejoint/>')
    model, data = load(xml.format(diameter=DIAMETER, vacuum=VACUUM, mass=1, offset=0.004, config=""))
    model.opt.gravity[2] = 0
    data.ctrl[0] = 1
    mujoco.mj_step(model, data, 500)
    mujoco.mj_subtreeVel(model, data)
    assert data.sensordata[2] > 10
    momentum = model.body_subtreemass[0] * data.subtree_linvel[0]
    np.testing.assert_allclose(momentum, 0, atol=1e-6)
