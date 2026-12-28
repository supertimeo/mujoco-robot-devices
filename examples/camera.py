"""Compare les effets de la caméra réaliste sur une même scène, dans examples/output/camera.png"""

import math
from pathlib import Path

import cv2
import mujoco
import numpy as np
from mujoco import mjrf

import mujoco_robot_devices as devices
from mujoco_robot_devices.rendering import ModelScene, Renderer, View

SCENE = """
<mujoco>
  <visual><map znear="0.01"/><quality offsamples="4"/></visual>
  <asset>
    <texture name="floor" type="2d" builtin="checker" rgb1=".85 .85 .85" rgb2=".15 .2 .3" width="512" height="512"/>
    <material name="floor" texture="floor" texrepeat="12 12"/>
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom type="plane" size="4 4 .1" material="floor"/>
    <body name="box" pos="0.6 0.12 0.1"><freejoint/><geom type="box" size=".05 .05 .1" rgba=".9 .2 .1 1"/></body>
    <body pos="2.2 -0.3 0.2"><geom type="sphere" size=".2" rgba=".1 .7 .2 1"/></body>
    <body name="rig" pos="0 0 0.35" euler="0 12 0"><freejoint/>
      <geom size=".01" pos="-.1 0 0"/><camera name="camera" xyaxes="0 -1 0 0 0 1" fovy="45"/></body>
  </worldbody>
</mujoco>"""
WIDTH, HEIGHT = 960, 540
BRIGHT = {"brightness": 5.0}  # la scène est peu éclairée
EFFECTS = {
    "aucun effet": {},
    "bruit": {"full_well": 1500, "read_noise": 5},
    "mise au point": {"f_number": 0.5, "focus_distance": 0.6, "sensor_height": 0.005},
    "mouvement": {"exposure_time": 0.03},
    "distorsion et vignettage": {"distortion": (-0.35, 0.1, 0, 0, 0), "vignetting": 0.6},
    "preset webcam": {"preset": "webcam"},
}


def film(effects: dict) -> np.ndarray:
    """Filme trois images pendant que la caméra tourne et que la boîte glisse, et renvoie la dernière (BGR)"""
    spec = mujoco.MjSpec.from_string(SCENE)
    devices.add_camera_effects(spec, "camera", channel_order="bgr", **BRIGHT, **effects)
    model = spec.compile()
    data = mujoco.MjData(model)

    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    context = mjrf.Context(mjrf.ContextConfig(graphics_api=mjrf.GraphicsApi.GRAPHICS_API_OPENGL))
    renderer = Renderer(context)
    renderer.target("image", image, mjrf.PixelFormat.PIXEL_FORMAT_RGB8)
    scene = ModelScene(context, model, renderer.scene("scene"))
    view = View("scene", "image", post_processing=False, shadows=False, skybox=False, haze=False)
    camera = mujoco.MjvCamera()
    camera.type = int(mujoco.mjtCamera.mjCAMERA_FIXED)
    camera.fixedcamid = model.camera("camera").id

    rig = model.body("rig").quat
    for step in (-2, -1, 0):
        data.time = (step + 2) / 30
        yaw = 1.0 * step / 30
        data.joint(0).qpos[1] = 0.12 + 1.0 * step / 30
        turn = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
        mujoco.mju_mulQuat(data.joint(1).qpos[3:], turn, rig)
        mujoco.mj_kinematics(model, data)
        mujoco.mj_camlight(model, data)
        scene.update(data)
        view.camera = mujoco.mjv_camera2GLCamera(model, data, camera)
        renderer.render([view])

    # La scène du modèle doit être libérée avant le contexte
    del scene
    del renderer
    return image


tiles = []
for name, effects in EFFECTS.items():
    tile = cv2.resize(film(effects), (640, 360), interpolation=cv2.INTER_AREA)
    cv2.putText(tile, name, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
    tiles.append(tile)
output = Path(__file__).with_name("output") / "camera.png"
output.parent.mkdir(exist_ok=True)
cv2.imwrite(str(output), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]))
print(f"Image enregistrée : {output}")
