"""Interruptions du moteur DC à codeur : exécuter du code Python à chaque impulsion, comme `attachInterrupt` d'Arduino."""

import ctypes
import itertools
import weakref
from collections.abc import Callable
from typing import NamedTuple

import mujoco

from mujoco_robot_devices import LIBRARY_PATH


class Pulse(NamedTuple):
    """Impulsion d'un codeur"""

    time: float
    """Instant de l'impulsion (s), plus précis que le pas de simulation"""
    direction: int
    """1 ou -1 selon le sens de rotation ; toujours 1 avec `channels=1`"""


_handlers: dict[int, Callable[[Pulse], object]] = {}
_tokens = itertools.count(1)


# Une seule fonction C pour toutes les interruptions : elle n'est jamais libérée, même si une interruption se détache
# elle-même pendant son exécution
@ctypes.CFUNCTYPE(None, ctypes.c_int64, ctypes.c_double, ctypes.c_int)
def _dispatch(token: int, time: float, direction: int) -> None:
    _handlers[token](Pulse(time, direction))


_interrupt = ctypes.CDLL(str(LIBRARY_PATH)).rd_dc_encoder_interrupt
_interrupt.restype = ctypes.c_int64
_interrupt.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int64]


def _replace(data: mujoco.MjData, motor: str | int, callback: ctypes.c_void_p | None, token: int) -> None:
    """Remplace l'interruption d'un moteur et oublie la précédente"""
    model = data.model
    actuator = model.actuator(motor).id
    previous = _interrupt(model._address, data._address, actuator, callback, token)
    if previous < 0:
        raise ValueError(f"actuator {motor!r} is not a robot_devices.dc_encoder motor")
    _handlers.pop(previous, None)


def attach_interrupt(data: mujoco.MjData, motor: str | int, handler: Callable[[Pulse], object]) -> None:
    """Exécute `handler(pulse)` à chaque impulsion du codeur d'un moteur, pendant `mj_step`

    `motor` est le nom ou le numéro de l'actionneur. Un moteur a une seule interruption : une nouvelle remplace
    l'ancienne. Elle reste attachée après `mj_resetData`, mais n'est pas transmise aux copies de `data`.

    Comme sur un microcontrôleur, `handler` doit être court : la simulation attend qu'il ait fini. Il peut lire `data` et
    écrire dans `data.ctrl`, mais ne doit pas faire avancer ni réinitialiser la simulation.
    """
    if not callable(handler):
        raise TypeError("handler must be callable")
    token = next(_tokens)
    _handlers[token] = handler
    try:
        _replace(data, motor, ctypes.cast(_dispatch, ctypes.c_void_p), token)
    except BaseException:
        del _handlers[token]
        raise
    weakref.finalize(data, _handlers.pop, token, None)


def detach_interrupt(data: mujoco.MjData, motor: str | int) -> None:
    """Retire l'interruption d'un moteur ; sans effet s'il n'en a pas"""
    _replace(data, motor, None, 0)
