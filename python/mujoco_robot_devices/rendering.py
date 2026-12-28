"""Rendu MJRF (Filament) des caméras réalistes.

S'utilise comme les classes officielles : il suffit d'importer `Renderer`, `View` et `ModelScene` depuis ce module.
Une vue placée sur une caméra qui porte le plugin `robot_devices.camera` reçoit les effets réglés dans le modèle.
Toutes les autres vues sont rendues normalement.
"""

import ctypes
import dataclasses
import math
import weakref

import mujoco

# noinspection PyUnresolvedReferences
import mujoco.studio.window  # noqa: F401  (enregistre les ressources de Filament, requis avant tout contexte)
import numpy as np
from mujoco import mjrf
from mujoco.rendering.filament import model_scene as _model_scene
from mujoco.rendering.filament import renderer as _renderer
from mujoco.rendering.filament.renderer import View

from mujoco_robot_devices import LIBRARY_PATH

__all__ = ["ModelScene", "Renderer", "View"]

_NEEDS_DEPTH, _NEEDS_SEGMENTATION = 1, 2
_AUXILIARY_SCALE = 4  # la profondeur et la segmentation sont rendues à une résolution quatre fois plus faible
_CHANNELS = {mjrf.PixelFormat.PIXEL_FORMAT_RGB8: 3, mjrf.PixelFormat.PIXEL_FORMAT_RGBA8: 4}


class _CameraInfo(ctypes.Structure):
    _fields_ = [
        ("render_width", ctypes.c_int),
        ("render_height", ctypes.c_int),
        ("accumulate", ctypes.c_int),
        ("samples", ctypes.c_int),
        ("exposure_time", ctypes.c_double),
        ("rolling_shutter", ctypes.c_double),
    ]


def _load_library() -> ctypes.CDLL:
    library = ctypes.CDLL(str(LIBRARY_PATH))
    pointer, integer, real = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
    signatures = {
        "rd_camera_exists": (integer, [pointer, integer]),
        "rd_camera_create": (
            pointer,
            [pointer, integer, integer, integer, real, real, real, ctypes.POINTER(_CameraInfo), ctypes.c_char_p, integer],
        ),
        "rd_camera_destroy": (None, [pointer]),
        "rd_camera_prepare": (integer, [pointer, pointer, pointer]),
        "rd_camera_accumulate": (None, [pointer, pointer, integer, integer]),
        "rd_camera_process": (
            None,
            [pointer, pointer, pointer, pointer, integer, integer, real, real, pointer, integer],
        ),
    }
    for name, (result, arguments) in signatures.items():
        function = getattr(library, name)
        function.restype, function.argtypes = result, arguments
    return library


_library = _load_library()
_scenes: weakref.WeakSet["ModelScene"] = weakref.WeakSet()


class ModelScene(_model_scene.ModelScene):
    """`ModelScene` officielle, qui retient en plus l'état affiché pour calculer les effets de caméra"""

    def __init__(self, ctx: mjrf.Context, model: mujoco.MjModel, scene: mjrf.Scene | None = None):
        super().__init__(ctx, model, scene)
        self.model = model
        self.data: mujoco.MjData | None = None
        _scenes.add(self)

    def update(self, data: mujoco.MjData):
        super().update(data)
        self.data = data


class _Auxiliary:
    """Images de profondeur et de segmentation en basse résolution

    Un second contexte graphique est nécessaire : changer de mode de dessin dans le contexte de la couleur oblige
    Filament à reconstruire ses matériaux, ce qui coûte bien plus cher que le rendu lui-même.
    """

    def __init__(self, model: mujoco.MjModel, width: int, height: int):
        context = mjrf.Context(mjrf.ContextConfig(graphics_api=mjrf.GraphicsApi.GRAPHICS_API_OPENGL))
        self.depth = np.zeros((height, width), dtype=np.float32)
        self.segmentation = np.zeros((height, width, 4), dtype=np.uint8)
        self._renderer = _renderer.Renderer(context)
        self._renderer.target("depth", self.depth, mjrf.PixelFormat.PIXEL_FORMAT_R32F)
        self._renderer.target("segmentation", self.segmentation, mjrf.PixelFormat.PIXEL_FORMAT_RGBA8)
        self._scene = _model_scene.ModelScene(context, model, self._renderer.scene("scene"))

    def render(self, data: mujoco.MjData, camera: mjrf.Camera, segmentation: bool) -> None:
        self._scene.update(data)
        options = dict(post_processing=False, reflections=False, shadows=False, skybox=False, haze=False)
        modes = {"depth": mjrf.DrawMode.DRAW_MODE_DEPTH}
        if segmentation:
            modes["segmentation"] = mjrf.DrawMode.DRAW_MODE_SEGMENTATION_BY_ID
        for target, mode in modes.items():
            self._renderer.render([View("scene", target, camera=camera, draw_mode=mode, **options)])

    def close(self) -> None:
        # La scène du modèle doit disparaître avant le contexte qui la porte
        del self._scene
        del self._renderer


class _CameraEffects:
    """Traitement C++ d'une caméra pour une taille d'image donnée"""

    def __init__(self, model: mujoco.MjModel, camera_id: int, width: int, height: int, frustum: tuple[float, ...]):
        self.info = _CameraInfo()
        self.model = model
        error = ctypes.create_string_buffer(256)
        handle = _library.rd_camera_create(
            model._address, camera_id, width, height, *frustum, ctypes.byref(self.info), error, len(error)
        )
        if not handle:
            raise ValueError(f"Camera '{model.camera(camera_id).name}': {error.value.decode()}")
        self._handle = handle
        self._finalizer = weakref.finalize(self, _library.rd_camera_destroy, handle)
        self.image = np.zeros((self.info.render_height, self.info.render_width, 4), dtype=np.uint8)
        self.scale = self.info.render_height / height
        self._auxiliary: _Auxiliary | None = None
        self._scratch: mujoco.MjData | None = None
        self._previous: tuple[float, np.ndarray] | None = None
        self._velocity = np.zeros(model.nv)

    def render_auxiliary(self, data: mujoco.MjData, camera: mjrf.Camera) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Rend la profondeur et la segmentation si cette image en a besoin"""
        needs = _library.rd_camera_prepare(self._handle, self.model._address, data._address)
        if not needs:
            return None, None
        if self._auxiliary is None:
            size = [math.ceil(n / _AUXILIARY_SCALE) for n in (self.info.render_width, self.info.render_height)]
            self._auxiliary = _Auxiliary(self.model, *size)
        segmentation = bool(needs & _NEEDS_SEGMENTATION)
        self._auxiliary.render(data, camera, segmentation)
        return self._auxiliary.depth, self._auxiliary.segmentation if segmentation else None

    def process(
        self,
        accumulated: bool,
        depth: np.ndarray | None,
        segmentation: np.ndarray | None,
        camera: mjrf.Camera,
        output: np.ndarray,
    ) -> None:
        height, width = depth.shape if depth is not None else (0, 0)
        _library.rd_camera_process(
            self._handle,
            None if accumulated else self.image.ctypes.data,
            None if depth is None else depth.ctypes.data,
            None if segmentation is None else segmentation.ctypes.data,
            width,
            height,
            camera.frustum_near,
            camera.frustum_far,
            output.ctypes.data,
            output.shape[2],
        )

    def accumulate(self, index: int) -> None:
        _library.rd_camera_accumulate(self._handle, self.image.ctypes.data, index, self.info.samples)

    def substeps(self, data: mujoco.MjData):
        """États du modèle répartis sur la durée de la prise de vue, centrés sur l'instant présent"""
        if self._scratch is None:
            self._scratch = mujoco.MjData(self.model)
        if self._previous is None or data.time < self._previous[0]:
            self._velocity[:] = 0
        elif data.time > self._previous[0]:
            mujoco.mj_differentiatePos(
                self.model, self._velocity, data.time - self._previous[0], self._previous[1], data.qpos
            )
        self._previous = (data.time, data.qpos.copy())
        span = self.info.exposure_time + self.info.rolling_shutter
        scratch = self._scratch
        for index in range(self.info.samples):
            scratch.qpos[:] = data.qpos
            scratch.mocap_pos[:], scratch.mocap_quat[:] = data.mocap_pos, data.mocap_quat
            offset = ((index + 0.5) / self.info.samples - 0.5) * span
            mujoco.mj_integratePos(self.model, scratch.qpos, self._velocity, offset)
            mujoco.mj_kinematics(self.model, scratch)
            mujoco.mj_comPos(self.model, scratch)  # requis par le mode de suivi de certaines caméras et lumières
            mujoco.mj_camlight(self.model, scratch)
            yield index, scratch

    def close(self) -> None:
        if self._auxiliary is not None:
            self._auxiliary.close()
            self._auxiliary = None
        self._finalizer()


class Renderer(_renderer.Renderer):
    """`Renderer` officiel, qui applique les effets des caméras réalistes"""

    def __init__(self, ctx: mjrf.Context):
        super().__init__(ctx)
        self._effects: dict[tuple, _CameraEffects] = {}

    def render(self, views: list[View]):
        plain = []
        for view in views:
            found = self._find_camera(view)
            if found is None:
                plain.append(view)
            else:
                self._render_camera(view, *found)
        if plain:
            super().render(plain)

    def _find_camera(self, view: View) -> tuple[ModelScene, int] | None:
        """Cherche la caméra réaliste du modèle dont la pose est celle de la vue"""
        read = self._reads.get(view.target)
        if view.camera is None or view.draw_mode != mjrf.DrawMode.DRAW_MODE_DEFAULT:
            return None
        if read is None or read.format not in _CHANNELS:
            return None
        scene = next((s for s in _scenes if s.data is not None and s.scene is self._scenes.get(view.scene)), None)
        if scene is None:
            return None
        camera = self._to_mjrf_camera(view.camera)
        slope = camera.frustum_top / camera.frustum_near
        chosen, smallest_gap = None, math.inf
        for camera_id in range(scene.model.ncam):
            axes = scene.data.cam_xmat[camera_id].reshape(3, 3)
            if (
                np.allclose(camera.pos, scene.data.cam_xpos[camera_id], atol=1e-5)
                and np.allclose(camera.forward, -axes[:, 2], atol=1e-5)
                and np.allclose(camera.up, axes[:, 1], atol=1e-5)
            ):
                # Plusieurs caméras au même endroit : le champ de vision les départage
                gap = abs(slope - self._vertical_slope(scene, camera_id))
                if gap < smallest_gap:
                    chosen, smallest_gap = camera_id, gap
        if chosen is None or not _library.rd_camera_exists(scene.model._address, chosen):
            return None
        return scene, chosen

    @staticmethod
    def _vertical_slope(scene: ModelScene, camera_id: int) -> float:
        """Tangente du demi-angle de vision vers le haut d'une caméra du modèle"""
        fixed = mujoco.MjvCamera()
        fixed.type = int(mujoco.mjtCamera.mjCAMERA_FIXED)
        fixed.fixedcamid = camera_id
        camera = mujoco.mjv_camera2GLCamera(scene.model, scene.data, fixed)
        return camera.frustum_top / camera.frustum_near

    def _render_camera(self, view: View, scene: ModelScene, camera_id: int) -> None:
        if tuple(view.viewport) != (0.0, 0.0, 1.0, 1.0):
            raise ValueError("A camera with robot_devices.camera effects must fill its whole target.")
        if getattr(view.camera, "orthographic", 0):
            raise ValueError("robot_devices.camera does not support orthographic cameras.")
        read = self._reads[view.target]
        camera = self._to_mjrf_camera(view.camera)
        frustum = (camera.frustum_bottom, camera.frustum_top, camera.frustum_near)
        key = (view.scene, view.target, camera_id)
        effects = self._effects.get(key)
        signature = (read.size, frustum)
        if effects is None or effects.model is not scene.model or effects.signature != signature:
            if effects is not None:
                effects.close()
            effects = self._effects[key] = _CameraEffects(scene.model, camera_id, *read.size, frustum)
            effects.signature = signature
            super().target(self._target_name(key), effects.image, mjrf.PixelFormat.PIXEL_FORMAT_RGBA8)

        output = np.asarray(read.buffer[1])
        if not output.flags.c_contiguous:
            raise ValueError("The target of a camera with robot_devices.camera effects must be contiguous.")
        data = scene.data
        color = dataclasses.replace(view, target=self._target_name(key), camera=self._widen(camera, effects.scale))
        depth, segmentation = effects.render_auxiliary(data, color.camera)
        accumulated = bool(effects.info.accumulate and effects.info.exposure_time + effects.info.rolling_shutter > 0)
        if accumulated:
            self._accumulate(color, scene, effects, camera_id)
        else:
            super().render([color])
        effects.process(accumulated, depth, segmentation, camera, output)

    def _accumulate(self, view: View, scene: ModelScene, effects: _CameraEffects, camera_id: int) -> None:
        data = scene.data
        fixed = mujoco.MjvCamera()
        fixed.type = int(mujoco.mjtCamera.mjCAMERA_FIXED)
        fixed.fixedcamid = camera_id
        for index, substep in effects.substeps(data):
            scene.update(substep)
            view.camera = self._widen(
                self._to_mjrf_camera(mujoco.mjv_camera2GLCamera(scene.model, substep, fixed)), effects.scale
            )
            super().render([view])
            effects.accumulate(index)
        scene.update(data)

    @staticmethod
    def _target_name(key: tuple) -> str:
        return "robot_devices/{}/{}/{}".format(*key)

    @staticmethod
    def _widen(camera: mjrf.Camera, scale: float) -> mjrf.Camera:
        """Agrandit le champ de vision, pour les bords qu'une distorsion ramène dans l'image"""
        if scale == 1:
            return camera
        return mjrf.Camera(
            pos=camera.pos,
            forward=camera.forward,
            up=camera.up,
            frustum_bottom=camera.frustum_bottom * scale,
            frustum_top=camera.frustum_top * scale,
            frustum_near=camera.frustum_near,
            frustum_far=camera.frustum_far,
        )

    def __del__(self):
        for effects in self.__dict__.get("_effects", {}).values():
            effects.close()
