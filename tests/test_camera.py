"""Effets de caméra appliqués à des images synthétiques, sans carte graphique"""

import ctypes

import cv2
import mujoco
import numpy as np
import pytest

import mujoco_robot_devices as devices
from mujoco_robot_devices.rendering import _CameraInfo, _library

NEAR, FAR = 0.01, 100.0
FOVY = 45.0


class FakeRender:
    """Remplace le rendu : fournit au traitement une image, une profondeur et une segmentation choisies"""

    def __init__(self, width=320, height=240, **config):
        spec = mujoco.MjSpec()
        body = spec.worldbody.add_body(name="camera")
        body.add_freejoint()
        body.add_geom(size=[0.01, 0, 0])
        body.add_camera(name="camera", fovy=FOVY)
        thing = spec.worldbody.add_body(name="object")
        thing.add_freejoint()
        thing.add_geom(name="object", size=[1, 0, 0])
        devices.add_camera_effects(spec, "camera", **config)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.data.joint(1).qpos[:3] = [0, 0, -2]
        self.width, self.height = width, height
        self.focal = height / 2 / np.tan(np.radians(FOVY / 2))
        self.info = _CameraInfo()
        top = NEAR * np.tan(np.radians(FOVY / 2))
        error = ctypes.create_string_buffer(256)
        self.handle = _library.rd_camera_create(
            self.model._address, 0, width, height, -top, top, NEAR, ctypes.byref(self.info), error, 256
        )
        if not self.handle:
            raise ValueError(error.value.decode())

    def __del__(self):
        if getattr(self, "handle", None):
            _library.rd_camera_destroy(self.handle)

    def process(self, image, depth=1.0, time=0.0, channels=4, segmentation=None):
        """depth : distance uniforme (m) ou image basse résolution des distances"""
        self.data.time = time
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        needs = _library.rd_camera_prepare(self.handle, self.model._address, self.data._address)
        rw, rh = self.info.render_width, self.info.render_height
        assert image.shape == (rh, rw, 4)
        small = (-(-rh // 4), -(-rw // 4))
        distance = np.broadcast_to(np.asarray(depth, dtype=np.float64), small)
        raw = np.ascontiguousarray(((NEAR * FAR / distance - NEAR) / (FAR - NEAR)).astype(np.float32))
        image = np.ascontiguousarray(image)
        ids = None if segmentation is None else np.ascontiguousarray(segmentation)
        out = np.zeros((self.height, self.width, channels), np.uint8)
        _library.rd_camera_process(
            self.handle, image.ctypes.data, raw.ctypes.data if needs & 1 else None,
            ids.ctypes.data if ids is not None and needs & 2 else None,
            small[1], small[0], NEAR, FAR, out.ctypes.data, channels,
        )  # fmt: skip
        return out


def flat(level, width=320, height=240):
    image = np.empty((height, width, 4), np.uint8)
    image[..., :3], image[..., 3] = level, 255
    return image


def scene(width=320, height=240, seed=0):
    """Image détaillée mais lisse"""
    random = np.random.default_rng(seed).integers(0, 256, (height // 8 + 2, width // 8 + 2, 3), dtype=np.uint8)
    image = flat(0, width, height)
    image[..., :3] = cv2.resize(random, (width, height), interpolation=cv2.INTER_CUBIC)
    return image


def test_neutral_camera_changes_nothing():
    image = scene()
    np.testing.assert_array_equal(FakeRender().process(image), image)
    np.testing.assert_array_equal(FakeRender().process(image, channels=3), image[..., :3])
    np.testing.assert_array_equal(FakeRender(channel_order="bgr").process(image, channels=3), image[..., [2, 1, 0]])


@pytest.mark.parametrize("config", [{"preset": "webcam"}, {"jpeg_quality": 40}, {"preset": "webcam", "auto_exposure": True}])
def test_bgr_is_the_same_image(config):
    image = scene()
    rgb = FakeRender(**config).process(image, channels=3)
    bgr = FakeRender(channel_order="bgr", **config).process(image, channels=3)
    np.testing.assert_array_equal(rgb, bgr[..., [2, 1, 0]])


@pytest.mark.parametrize("gain", [1, 4])
def test_noise_follows_photon_statistics(gain):
    full_well, read_noise = 5000, 20
    for level in (40, 128, 200):
        out = FakeRender(full_well=full_well, read_noise=read_noise, gain=gain).process(flat(level))[..., :3]
        signal = level / 255
        expected = 255 * np.sqrt(signal * gain / full_well + (gain * read_noise / full_well) ** 2 + 1 / 12 / 255**2)
        assert out.mean() == pytest.approx(level, abs=0.25)
        assert out.std() == pytest.approx(expected, rel=0.03)


def test_noise_changes_every_frame_but_is_reproducible():
    def film(seed, threads=0):
        camera = FakeRender(full_well=2000, seed=seed, threads=threads)
        return [camera.process(flat(128), time=t) for t in (0, 0.1)]

    first, again, other, single = film(1), film(1), film(2), film(1, threads=1)
    np.testing.assert_array_equal(first, again)
    np.testing.assert_array_equal(first, single)
    assert np.any(first[0] != first[1])
    assert np.any(first[0] != other[0])


def test_fixed_noise_and_dead_pixels_do_not_move():
    camera = FakeRender(fixed_noise=0.05, dead_pixels=0.01)
    first, second = (camera.process(flat(128), time=t)[..., :3].astype(int) for t in (0, 1))
    np.testing.assert_array_equal(first, second)
    stuck = ((first == 0) | (first == 255)).any(axis=2)
    assert stuck.mean() == pytest.approx(0.01, rel=0.2)
    assert first[~stuck].std() == pytest.approx(0.05 * 128, rel=0.05)


@pytest.mark.parametrize("sigma", [0.5, 1.5, 5])
def test_lens_blur_matches_gaussian(sigma):
    image = scene()
    size = 2 * int(np.ceil(3 * sigma)) + 1
    expected = cv2.GaussianBlur(image, (size, size), sigma, borderType=cv2.BORDER_REPLICATE)
    out = FakeRender(lens_blur=sigma).process(image)
    assert np.abs(out.astype(int) - expected).max() <= 1


def test_vignetting_brightness_gamma_white_balance():
    out = FakeRender(vignetting=0.6).process(flat(200))[..., 0]
    assert out[120, 160] == 200
    assert out[0, 0] == pytest.approx(80, abs=2)
    assert np.all(FakeRender(brightness=0.5).process(flat(200))[..., :3] == 100)
    assert np.all(np.abs(FakeRender(gamma=2.2).process(flat(64))[..., :3] - 255 * (64 / 255) ** (1 / 2.2)) < 1)
    assert FakeRender(white_balance=(1.5, 1, 0.5)).process(flat(100))[0, 0].tolist() == [150, 100, 50, 255]


@pytest.mark.parametrize("coefficients", [(-0.3, 0.1, 0, 0, 0), (0.2, 0, 0, 0, 0), (-0.2, 0.05, 0.004, -0.003, 0.01)])
def test_distortion_matches_opencv(coefficients):
    camera = FakeRender(distortion=coefficients)
    rw, rh, f = camera.info.render_width, camera.info.render_height, camera.focal

    def pattern(x, y):  # couleur lisse fonction de la direction du rayon
        return 127.5 + 100 * np.sin(9 * x) * np.cos(7 * y)

    ys, xs = np.mgrid[0:rh, 0:rw]
    image = flat(0, rw, rh)
    image[..., :3] = np.rint(pattern((xs + 0.5 - rw / 2) / f, (ys + 0.5 - rh / 2) / f))[..., None]
    out = camera.process(image)[..., 0].astype(float)
    # Rayon réel de chaque pixel selon OpenCV (centres de pixels décalés de 0,5 par rapport à OpenCV)
    ys, xs = np.mgrid[0:240, 0:320]
    matrix = np.array([[f, 0, 159.5], [0, f, 119.5], [0, 0, 1]])
    points = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float64)
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-12)
    rays = cv2.undistortPoints(points, matrix, np.array(coefficients), None, None, None, criteria).reshape(240, 320, 2)
    assert np.abs(out - pattern(rays[..., 0], rays[..., 1])).max() < 2


def test_chromatic_aberration_moves_red_and_blue():
    camera = FakeRender(chromatic_aberration=0.02)
    image = flat(0, camera.info.render_width, camera.info.render_height)
    edge = camera.info.render_width // 2 + 100
    image[:, edge:, :3] = 255
    row = camera.process(image)[120, :, :3].astype(int)
    red, green, blue = (np.argmax(row[:, c] > 127) - 160 for c in range(3))
    assert (red, green, blue) == (pytest.approx(102, abs=1), pytest.approx(100, abs=1), pytest.approx(98, abs=1))


def test_out_of_focus_point_becomes_the_right_disc():
    f_number, focus, sensor, depth = 0.3, 0.5, 0.005, 2.0
    camera = FakeRender(f_number=f_number, focus_distance=focus, sensor_height=sensor, motion_samples=64)
    image = flat(0)
    image[116:124, 156:164, :3] = 255
    out = camera.process(image, depth=depth)[..., 0].astype(float)
    focal = camera.focal * sensor / 240  # focale réelle (m)
    diameter = focal**2 / (f_number * (focus - focal)) * abs(depth - focus) / depth / (sensor / 240)
    assert diameter > 6
    assert out.sum() == pytest.approx(64 * 255, rel=0.05)
    ys, xs = np.nonzero(out > 2)
    assert np.ptp(xs) + 1 == pytest.approx(diameter + 8, abs=3)
    assert np.ptp(ys) + 1 == pytest.approx(diameter + 8, abs=3)
    # À la distance de netteté, rien ne change
    np.testing.assert_array_equal(camera.process(scene(), depth=focus), scene())


def test_autofocus_reaches_the_center_object():
    camera = FakeRender(f_number=1, focus_distance=10, sensor_height=0.005, autofocus=True, autofocus_time=0.2)
    camera.process(scene(), depth=0.6)
    sharp = camera.process(scene(), depth=0.6, time=0.1)
    assert np.abs(sharp.astype(int) - scene()).max() <= 1
    blurred = camera.process(scene(), depth=3, time=0.13)  # l'objet change de distance : flou, puis net
    assert np.abs(blurred.astype(int) - scene()).max() > 10
    for k in range(60):
        settled = camera.process(scene(), depth=3, time=0.2 + k / 20)
    assert np.abs(settled.astype(int) - scene()).max() <= 1


def test_motion_blur_length():
    """Caméra en translation devant un mur : une ligne s'étale sur vitesse x pose x focale / distance"""
    camera = FakeRender(exposure_time=0.02, motion_samples=32)
    image = flat(0)
    image[:, 160:, :3] = 200
    camera.process(image, depth=1.0)
    camera.data.joint(0).qpos[0] = 1.0 / 30 * 2  # 2 m/s
    out = camera.process(image, depth=1.0, time=1 / 30)[120, :, 0].astype(float)
    length = 2 * 0.02 * camera.focal
    ramp = np.clip((np.arange(320) + 0.5 - 160) / length + 0.5, 0, 1) * 200
    assert np.abs(out - ramp).max() < 12
    # Même instant rendu à nouveau : même image ; puis caméra arrêtée : image nette
    np.testing.assert_array_equal(camera.process(image, depth=1.0, time=1 / 30)[120, :, 0], out)
    np.testing.assert_array_equal(camera.process(image, depth=1.0, time=2 / 30), image)


def test_rolling_shutter_slants_vertical_lines():
    camera = FakeRender(rolling_shutter=0.02)
    image = flat(0)
    image[:, 160:, :3] = 200
    camera.process(image, depth=1.0)
    camera.data.joint(0).qpos[0] = 2 / 30
    out = camera.process(image, depth=1.0, time=1 / 30)[..., 0]
    edges = np.argmax(out > 100, axis=1)
    # La caméra va vers la droite : le décor glisse vers la gauche, de plus en plus au fil des lignes
    slope = -2 * 0.02 * camera.focal / 240
    np.testing.assert_allclose(edges, 160 + slope * (np.arange(240) - 119.5), atol=1)


def test_only_the_moving_object_is_blurred():
    camera = FakeRender(exposure_time=0.02, motion_samples=32)
    image = scene()
    image[80:160, 120:200, :3] = [255, 0, 0]
    depth = np.full((60, 80), 5.0)
    depth[20:40, 30:50] = 1.0
    ids = np.zeros((60, 80, 4), np.uint8)
    ids[20:40, 30:50, 0] = camera.model.geom("object").id + 1
    camera.data.joint(1).qpos[:3] = [0, 0, -2]
    camera.process(image, depth, segmentation=ids)
    camera.data.joint(1).qpos[0] = 1 / 30
    out = camera.process(image, depth, time=1 / 30, segmentation=ids).astype(int)
    length = 0.02 * camera.focal  # 1 m/s à 1 m
    margin = int(np.ceil(length / 2)) + 2
    far = np.ones((240, 320), bool)
    far[78:162, 120 - margin : 200 + margin] = False
    assert np.abs(out[far] - image[far]).max() <= 1  # le décor reste intact
    assert np.abs(out[90:150, 135:185] - image[90:150, 135:185]).max() <= 1  # l'intérieur uni aussi
    # Au bord de l'objet, moitié objet et moitié décor
    edge = out[90:150, 118:122, 0].mean()
    assert edge == pytest.approx((255 + image[90:150, 108:118, 0].mean()) / 2, abs=25)


def test_bayer_keeps_flat_colors():
    image = flat([200, 120, 40])
    np.testing.assert_allclose(FakeRender(bayer=True).process(image), image, atol=1)


def test_sharpness_only_changes_edges():
    image = flat(100)
    image[:, 160:, :3] = 150
    out = FakeRender(sharpness=1).process(image)[..., 0]
    assert np.all(out[:, :158] == 100) and np.all(out[:, 162:] == 150)
    assert out[100, 159] < 100 and out[100, 160] > 150


def test_auto_exposure_adapts_progressively():
    camera = FakeRender(auto_exposure=True, ae_target=0.4, ae_time=0.3)
    assert camera.process(flat(50))[..., 0].mean() == pytest.approx(102, abs=2)
    camera.process(flat(100), time=1 / 30)
    levels = [camera.process(flat(100), time=k / 30)[..., 0].mean() for k in range(2, 90)]
    assert levels[0] > 170
    assert levels[8] < levels[0]
    assert levels[-1] == pytest.approx(102, abs=2)


@pytest.mark.parametrize("quality", [15, 60, 90])
def test_jpeg_artifacts_match_a_real_encoder(quality):
    image = scene(seed=3)
    out = FakeRender(jpeg_quality=quality).process(image)[..., :3]
    options = [cv2.IMWRITE_JPEG_QUALITY, quality]
    real = cv2.imdecode(cv2.imencode(".jpg", image[..., [2, 1, 0]], options)[1], cv2.IMREAD_COLOR)[..., ::-1]
    # Bien plus proche du vrai JPEG que de l'image d'origine
    loss = np.sqrt(np.mean((real.astype(float) - image[..., :3]) ** 2))
    difference = np.sqrt(np.mean((real.astype(float) - out) ** 2))
    assert difference < 0.6 * loss + 0.5


@pytest.mark.parametrize("size", [(16, 16), (37, 53), (641, 479)])
def test_any_image_size(size):
    camera = FakeRender(*size, preset="webcam", distortion=(-0.1, 0, 0, 0, 0), jpeg_quality=50, dead_pixels=0.001)
    for k in range(3):
        camera.data.joint(0).qpos[0] = 0.05 * k
        out = camera.process(scene(camera.info.render_width, camera.info.render_height), depth=1.0, time=k / 30)
    assert 60 < out[..., :3].mean() < 190


@pytest.mark.parametrize(
    "config", [{"read_noise": 3}, {"f_number": -1}, {"preset": "phone"}, {"motion_samples": 1}, {"unknown": 1}]
)
def test_invalid_settings_are_rejected(config):
    with pytest.raises(ValueError):
        FakeRender(**config)


def test_impossible_distortion_is_explained():
    with pytest.raises(ValueError, match="distortion"):
        FakeRender(distortion=(-3, 0, 0, 0, 0))


def test_webcam_preset_keeps_markers_readable():
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(dictionary)
    for size in (30, 60):
        image = flat(180)
        marker = cv2.aruco.generateImageMarker(dictionary, 7, size)
        image[100 : 100 + size, 140 : 140 + size, :3] = marker[..., None]
        ids = detector.detectMarkers(FakeRender(preset="webcam").process(image, channels=3))[1]
        assert ids is not None and ids.ravel().tolist() == [7]
