"""Interruptions du moteur DC à codeur"""

import copy
import gc
import sys
import threading
import weakref

import mujoco
import numpy as np
import pytest

import mujoco_robot_devices as devices
from mujoco_robot_devices import interrupts


def make(count=1, integrator=mujoco.mjtIntegrator.mjINT_EULER, sensor=True, **config):
    spec = mujoco.MjSpec()
    spec.option.gravity = [0, 0, 0]
    spec.option.integrator = integrator
    for i in range(count):
        body = spec.worldbody.add_body(pos=[i, 0, 0])
        body.add_joint(name=f"j{i}", axis=[0, 0, 1], armature=1e-4)
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.03, 0.01, 0], mass=0.1)
        devices.add_dc_encoder(spec, f"m{i}", f"j{i}", sensor=f"s{i}" if sensor else None, **config)
    model = spec.compile()
    return model, mujoco.MjData(model)


@pytest.mark.parametrize("integrator", ["mjINT_EULER", "mjINT_IMPLICITFAST", "mjINT_RK4"])
@pytest.mark.parametrize("pulse_error", [0, 0.4])
def test_called_once_per_pulse(integrator, pulse_error):
    model, data = make(integrator=getattr(mujoco.mjtIntegrator, integrator), encoder_ratio=30, pulse_error=pulse_error)
    pulses = []
    devices.attach_interrupt(data, "m0", pulses.append)
    most = 0
    for k in range(1500):
        data.ctrl[0] = 1 if k < 700 else -1
        before = len(pulses)
        mujoco.mj_step(model, data)
        new = pulses[before:]
        assert sum(pulse.direction for pulse in new) == data.sensordata[0]
        most = max(most, len(new))
    assert most >= 3  # plusieurs impulsions dans un même pas
    assert {pulse.direction for pulse in pulses} == {1, -1}
    assert sum(pulse.direction for pulse in pulses) == data.sensordata[1]
    times = [pulse.time for pulse in pulses]
    assert times == sorted(times)


def test_runs_inside_a_single_long_step_call():
    """Aucune boucle Python nécessaire : l'interruption coupe l'appel en cours"""
    model, data = make(sensor=False)
    seen = []
    devices.attach_interrupt(data, 0, lambda pulse: seen.append(data.time - pulse.time))
    data.ctrl[0] = 1
    mujoco.mj_step(model, data, 1000)
    assert len(seen) == pytest.approx(5 * 2 * 11, abs=2)
    assert min(seen) >= 0.002 - 1e-9  # une impulsion est vue entre un et deux pas après son passage
    assert max(seen) <= 0.004 + 1e-9


def test_pulse_time_gives_the_real_speed():
    """L'écart entre deux impulsions mesure la vitesse, même avec plusieurs impulsions par pas"""
    model, data = make(encoder_ratio=30, no_load_rpm=300)
    data.ctrl[0] = 1
    mujoco.mj_step(model, data, 1000)
    times = []
    devices.attach_interrupt(data, "m0", lambda pulse: times.append(pulse.time))
    mujoco.mj_step(model, data, 200)
    periods = np.diff(times)
    np.testing.assert_allclose(periods, 1 / (5 * 330), rtol=1e-3)


def test_handler_can_drive_the_motor():
    model, data = make(pulses_per_revolution=20)
    count = 0

    def on_pulse(pulse):
        nonlocal count
        count += pulse.direction
        if count >= 60:
            data.ctrl[0] = 0

    devices.attach_interrupt(data, "m0", on_pulse)
    data.ctrl[0] = 0.5
    mujoco.mj_step(model, data, 3000)
    assert count >= 60
    assert abs(data.qvel[0]) < 1e-3
    assert data.qpos[0] / (2 * np.pi) == pytest.approx(3, abs=0.3)


def test_single_channel_has_no_direction():
    model, data = make(channels=1)
    directions = []
    devices.attach_interrupt(data, "m0", lambda pulse: directions.append(pulse.direction))
    data.ctrl[0] = -1
    mujoco.mj_step(model, data, 500)
    assert set(directions) == {1}


def test_motors_are_independent_and_can_be_replaced_or_detached():
    model, data = make(count=2)
    left, right, other = [], [], []
    devices.attach_interrupt(data, "m0", left.append)
    devices.attach_interrupt(data, "m1", right.append)
    data.ctrl[:] = 1, -0.5
    mujoco.mj_step(model, data, 500)
    assert {pulse.direction for pulse in left} == {1} and {pulse.direction for pulse in right} == {-1}
    assert len(left) > 1.5 * len(right)
    counts = len(left), len(right)
    devices.attach_interrupt(data, "m0", other.append)
    devices.detach_interrupt(data, "m1")
    devices.detach_interrupt(data, "m1")  # sans effet
    mujoco.mj_step(model, data, 500)
    assert (len(left), len(right)) == counts
    assert other


def test_handler_can_detach_itself():
    model, data = make(encoder_ratio=30)
    calls = []

    def once(pulse):
        calls.append(pulse)
        devices.detach_interrupt(data, "m0")

    devices.attach_interrupt(data, "m0", once)
    data.ctrl[0] = 1
    mujoco.mj_step(model, data, 1000)
    assert len(calls) == 1


def test_reset_and_state_restore_do_not_create_pulses():
    model, data = make()
    pulses = []
    devices.attach_interrupt(data, "m0", pulses.append)
    data.ctrl[0] = 1
    mujoco.mj_step(model, data, 500)
    size = mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION)
    state = np.empty(size)
    mujoco.mj_getState(model, data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    pulses.clear()
    mujoco.mj_step(model, data, 100)
    first = pulses.copy()
    mujoco.mj_setState(model, data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    pulses.clear()
    mujoco.mj_step(model, data, 100)
    assert pulses == first
    mujoco.mj_resetData(model, data)
    pulses.clear()
    mujoco.mj_step(model, data, 10)
    assert not pulses  # moteur arrêté
    data.ctrl[0] = 1
    mujoco.mj_step(model, data, 500)
    assert pulses  # toujours attachée


def test_copies_do_not_trigger_the_interrupt():
    model, data = make()
    pulses = []
    devices.attach_interrupt(data, "m0", pulses.append)
    data.ctrl[0] = 1
    other = copy.copy(data)
    mujoco.mj_step(model, other, 500)
    assert not pulses
    mujoco.mj_copyData(data, model, other)
    mujoco.mj_step(model, data, 100)
    assert pulses  # l'interruption de la destination est conservée


def test_step_from_another_thread():
    model, data = make()
    threads = set()
    devices.attach_interrupt(data, "m0", lambda pulse: threads.add(threading.get_ident()))
    data.ctrl[0] = 1
    worker = threading.Thread(target=mujoco.mj_step, args=(model, data, 1000))
    worker.start()
    identifier = worker.ident
    worker.join()
    assert threads == {identifier}


def test_error_in_handler_is_reported_and_simulation_goes_on(monkeypatch):
    errors = []
    monkeypatch.setattr(sys, "unraisablehook", lambda error: errors.append(error.exc_type))
    model, data = make()
    devices.attach_interrupt(data, "m0", lambda pulse: 1 / 0)
    data.ctrl[0] = 1
    mujoco.mj_step(model, data, 500)
    assert set(errors) == {ZeroDivisionError}
    assert data.time == pytest.approx(1)


def test_handlers_are_released_with_the_data():
    model, data = make()
    handler = lambda pulse: None  # noqa: E731
    devices.attach_interrupt(data, "m0", handler)
    reference = weakref.ref(handler)
    count = len(interrupts._handlers)
    del handler, data
    gc.collect()
    assert reference() is None
    assert len(interrupts._handlers) == count - 1


def test_invalid_arguments():
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body()
    body.add_joint(name="j")
    body.add_geom(size=[0.1, 0, 0])
    devices.add_servo(spec, "servo", "j")
    model = spec.compile()
    data = mujoco.MjData(model)
    count = len(interrupts._handlers)
    with pytest.raises(ValueError, match="dc_encoder"):
        devices.attach_interrupt(data, "servo", print)
    with pytest.raises(KeyError):
        devices.attach_interrupt(data, "unknown", print)
    with pytest.raises(TypeError):
        devices.attach_interrupt(data, "servo", None)
    assert len(interrupts._handlers) == count
