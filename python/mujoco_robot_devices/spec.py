"""Ajout des appareils à un MjSpec.

Les réglages (`**config`) portent les mêmes noms que les clés `<config>` du MJCF. Une clé inconnue ou une valeur
invalide fait échouer la compilation du modèle.
"""

from collections.abc import Sequence

import mujoco

ConfigValue = str | bool | int | float | Sequence[float]


def _format(value: ConfigValue) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, Sequence):
        return " ".join(repr(float(item)) for item in value)
    return repr(value)


def _add_instance(spec: mujoco.MjSpec, device: str, name: str, config: dict[str, ConfigValue]) -> mujoco.MjsPlugin:
    plugin_name = f"robot_devices.{device}"
    spec.activate_plugin(plugin_name)
    instance = spec.add_plugin(name=f"{name}_instance", plugin_name=plugin_name, active=True)
    instance.config = {key: _format(value) for key, value in config.items()}
    return instance


def _attach(element: mujoco.MjsSensor | mujoco.MjsActuator, instance: mujoco.MjsPlugin) -> None:
    """Rattache un capteur ou un actionneur à une instance de plugin"""
    element.plugin = instance
    element.plugin.name = instance.name
    element.plugin.active = True


def _add_sensor(
    spec: mujoco.MjSpec, name: str, instance: mujoco.MjsPlugin, objtype: mujoco.mjtObj, objname: str
) -> mujoco.MjsSensor:
    sensor = spec.add_sensor(name=name, type=mujoco.mjtSensor.mjSENS_PLUGIN, objtype=objtype, objname=objname)
    _attach(sensor, instance)
    return sensor


def _add_joint_motor(
    spec: mujoco.MjSpec,
    device: str,
    name: str,
    joint: str,
    sensor: str | None,
    gear: float,
    config: dict[str, ConfigValue],
) -> mujoco.MjsActuator:
    instance = _add_instance(spec, device, name, config)
    if sensor is not None:
        _add_sensor(spec, sensor, instance, mujoco.mjtObj.mjOBJ_JOINT, joint)
    actuator = spec.add_actuator(
        name=name, trntype=mujoco.mjtTrn.mjTRN_JOINT, target=joint, gear=[gear, 0, 0, 0, 0, 0]
    )
    _attach(actuator, instance)
    return actuator


def add_camera_effects(spec: mujoco.MjSpec, camera: str, **config: ConfigValue) -> mujoco.MjsSensor:
    """Rend réaliste une caméra existante du modèle (à utiliser avec `mujoco_robot_devices.rendering`)"""
    name = f"{camera}_effects"
    return _add_sensor(
        spec, name, _add_instance(spec, "camera", name, config), mujoco.mjtObj.mjOBJ_CAMERA, camera
    )


def add_lidar(spec: mujoco.MjSpec, name: str, site: str, **config: ConfigValue) -> mujoco.MjsSensor:
    """Ajoute un lidar sur un site (X vers l'avant, Z vers le haut)"""
    return _add_sensor(spec, name, _add_instance(spec, "lidar", name, config), mujoco.mjtObj.mjOBJ_SITE, site)


def add_radar(spec: mujoco.MjSpec, name: str, site: str, **config: ConfigValue) -> mujoco.MjsSensor:
    """Ajoute un radar ou un télémètre à ultrasons sur un site (X vers l'avant, Z vers le haut)"""
    return _add_sensor(spec, name, _add_instance(spec, "radar", name, config), mujoco.mjtObj.mjOBJ_SITE, site)


def add_suction_cup(
    spec: mujoco.MjSpec, name: str, site: str, sensor: str | None = None, **config: ConfigValue
) -> mujoco.MjsActuator:
    """Ajoute une ventouse et sa pompe sur un site placé au centre de la lèvre, axe Z vers l'objet

    `sensor` ajoute un capteur de ce nom : dépression (Pa), étanchéité (0 à 1), force (N).
    """
    instance = _add_instance(spec, "suction", name, config)
    if sensor is not None:
        _add_sensor(spec, sensor, instance, mujoco.mjtObj.mjOBJ_SITE, site)
    actuator = spec.add_actuator(
        name=name, trntype=mujoco.mjtTrn.mjTRN_SITE, target=site, ctrllimited=True, ctrlrange=[-1, 1]
    )
    _attach(actuator, instance)
    return actuator


def add_servo(spec: mujoco.MjSpec, name: str, joint: str, gear: float = 1.0, **config: ConfigValue) -> mujoco.MjsActuator:
    """Ajoute un servomoteur sur une articulation : `ctrl` est l'angle cible"""
    return _add_joint_motor(spec, "servo", name, joint, None, gear, config)


def add_stepper(
    spec: mujoco.MjSpec, name: str, joint: str, sensor: str | None = None, gear: float = 1.0, **config: ConfigValue
) -> mujoco.MjsActuator:
    """Ajoute un moteur pas à pas sur une articulation : `ctrl` est un nombre d'impulsions

    `sensor` ajoute un capteur de ce nom : impulsions commandées, impulsions réalisées, pas entiers perdus.
    """
    return _add_joint_motor(spec, "stepper", name, joint, sensor, gear, config)


def add_dc_encoder(
    spec: mujoco.MjSpec, name: str, joint: str, sensor: str | None = None, gear: float = 1.0, **config: ConfigValue
) -> mujoco.MjsActuator:
    """Ajoute un moteur DC à codeur sur une articulation

    `sensor` ajoute un capteur de ce nom : impulsions émises pendant le pas, total des impulsions.
    """
    return _add_joint_motor(spec, "dc_encoder", name, joint, sensor, gear, config)
