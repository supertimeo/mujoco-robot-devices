"""Rendu complet avec MJRF. Ces tests sont ignorés sur une machine sans carte graphique utilisable"""

import os

import mujoco
import numpy as np
import pytest

import mujoco_robot_devices as devices
from mujoco_robot_devices import rendering
from mujoco_robot_devices.rendering import ModelScene, Renderer, View
from mujoco import mjrf
from mujoco.rendering.filament import model_scene, renderer

XML = """
<mujoco>
  <visual><map znear="0.01"/></visual>
  <asset>
    <texture name="t" type="2d" builtin="checker" rgb1=".9 .9 .9" rgb2=".15 .2 .3" width="512" height="512"/>
    <material name="m" texture="t" texrepeat="12 12"/>
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" diffuse="3 3 3"/>
    <geom type="plane" size="4 4 .1" material="m"/>
    <body name="box" pos="0.6 0.1 0.1"><freejoint/><geom type="box" size=".05 .05 .1" rgba=".9 .2 .1 1"/></body>
    <body name="rig" pos="0 0 0.35" euler="0 15 0"><freejoint/>
      <geom size=".01" pos="-.1 0 0"/><camera name="camera" xyaxes="0 -1 0 0 0 1" fovy="45"/>
      <camera name="plain" xyaxes="0 -1 0 0 0 1" fovy="60"/></body>
  </worldbody>
</mujoco>"""
WIDTH, HEIGHT = 640, 360


def has_graphics() -> bool:
    # Sans pilote graphique, la création du contexte arrête le processus : on ne tente rien sur une CI
    return not os.environ.get("CI")


pytestmark = pytest.mark.skipif(not has_graphics(), reason="no graphics card")


class Film:
    """Rend une séquence avec les classes données, comme le ferait le simulateur"""

    def __init__(self, module=rendering, camera="camera", effects=None):
        spec = mujoco.MjSpec.from_string(XML)
        if effects is not None:
            devices.add_camera_effects(spec, "camera", **effects)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        scene_class = module.ModelScene if module is rendering else model_scene.ModelScene
        context = mjrf.Context(mjrf.ContextConfig(graphics_api=mjrf.GraphicsApi.GRAPHICS_API_OPENGL))
        self.image = np.zeros((HEIGHT, WIDTH, 4), np.uint8)
        self.renderer = module.Renderer(context)
        self.renderer.target("image", self.image, mjrf.PixelFormat.PIXEL_FORMAT_RGBA8)
        self.scene = scene_class(context, self.model, self.renderer.scene("scene"))
        self.view = View("scene", "image", post_processing=False, shadows=False, skybox=False, haze=False)
        self.camera = mujoco.MjvCamera()
        self.camera.type = int(mujoco.mjtCamera.mjCAMERA_FIXED)
        self.camera.fixedcamid = self.model.camera(camera).id

    def frame(self, time=0.0, yaw=0.0, box=0.0) -> np.ndarray:
        data = self.data
        data.time = time
        data.joint(0).qpos[1] = 0.1 + box
        rig = self.model.body("rig").quat
        mujoco.mju_mulQuat(data.joint(1).qpos[3:], np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]), rig)
        mujoco.mj_kinematics(self.model, data)
        mujoco.mj_camlight(self.model, data)
        self.scene.update(data)
        self.view.camera = mujoco.mjv_camera2GLCamera(self.model, data, self.camera)
        self.renderer.render([self.view])
        return self.image.copy()

    def close(self):
        del self.scene
        del self.renderer


def shoot(moves=((0, 0, 0),), **options):
    film = Film(**options)
    images = [film.frame(*move) for move in moves]
    film.close()
    return images[-1]


def test_camera_without_plugin_is_the_official_render():
    official = shoot(module=renderer)
    np.testing.assert_array_equal(shoot(), official)
    np.testing.assert_array_equal(shoot(effects={}), official)
    np.testing.assert_array_equal(
        shoot(effects={"preset": "webcam"}, camera="plain"), shoot(module=renderer, camera="plain")
    )


MOVES = [(k / 30, 0.8 * (k - 2) / 30, 1.0 * (k - 2) / 30) for k in range(3)]


@pytest.mark.parametrize("shutter", [{"exposure_time": 0.025}, {"rolling_shutter": 0.025}, {"exposure_time": 0.01, "rolling_shutter": 0.02}])
def test_vector_blur_is_close_to_accumulated_renders(shutter):
    """Le flou calculé doit être bien plus proche de la référence que l'image nette"""
    sharp = shoot(MOVES, effects={}).astype(float)
    vector = shoot(MOVES, effects={**shutter, "motion_samples": 32}).astype(float)
    reference = shoot(MOVES, effects={**shutter, "motion_blur": "accumulate", "motion_samples": 48}).astype(float)

    def error(image):
        return np.sqrt(np.mean((image - reference)[..., :3] ** 2))

    assert error(sharp) > 1.5
    assert error(vector) < 0.35 * error(sharp)


def test_still_scene_stays_sharp():
    still = [(k / 30, 0, 0) for k in range(3)]
    np.testing.assert_array_equal(
        shoot(still, effects={"exposure_time": 0.03, "rolling_shutter": 0.03}), shoot(still, effects={})
    )


def test_distorted_render_keeps_the_center_scale():
    plain = shoot(effects={}).astype(int)
    distorted = shoot(effects={"distortion": (-0.3, 0.1, 0, 0, 0)}).astype(int)
    center = np.s_[HEIGHT // 2 - 20 : HEIGHT // 2 + 20, WIDTH // 2 - 20 : WIDTH // 2 + 20, :3]
    assert np.abs(plain[center] - distorted[center]).mean() < 4
    assert np.abs(plain - distorted).mean() > 2
    assert distorted[-1, 100:-100, :3].sum(axis=1).min() > 0  # le bas de l'image est rempli


def test_partial_viewport_is_refused():
    film = Film(effects={"preset": "webcam"})
    film.view.viewport = (0.0, 0.0, 0.5, 0.5)
    with pytest.raises(ValueError, match="target"):
        film.frame()
    film.close()


def test_target_can_be_resized():
    film = Film(effects={"preset": "webcam"})
    film.frame()
    film.image = np.zeros((180, 320, 4), np.uint8)
    film.renderer.target("image", film.image, mjrf.PixelFormat.PIXEL_FORMAT_RGBA8)
    assert film.frame(1 / 30)[..., :3].std() > 10
    film.close()
