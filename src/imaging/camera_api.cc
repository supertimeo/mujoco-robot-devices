// API C appelée par mujoco_robot_devices.rendering (ctypes) : une instance par caméra et par taille d'image
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

#include "common/device.h"
#include "imaging/blur.h"
#include "imaging/develop.h"
#include "imaging/jpeg.h"
#include "imaging/lens.h"

#define ROBOT_DEVICES_API extern "C" __declspec(dllexport)

namespace robot_devices {
namespace {

constexpr int kNeedsDepth = 1, kNeedsSegmentation = 2;

struct Pipeline {
  CameraParams p;
  int width, height;                 // image finale
  int render_width, render_height;   // rendu, plus large si l'objectif déforme l'image
  double overscan_x = 1, overscan_y = 1;
  Pinhole output, render;
  MotionTracker tracker;
  std::unique_ptr<LensWarp> warp;
  BlurPass blur;
  BlurField field;
  JpegPass jpeg;
  Developer developer;
  ThreadPool pool;
  std::vector<uint8_t> blurred, warped, averaged;
  std::vector<float> sum;            // somme des rendus du mode accumulate
  double focus, exposure = 1;
  double last_time = 0, elapsed = 0;
  uint64_t frame = 0;

  Pipeline(const CameraParams& params, int camera, int w, int h, double frustum_bottom, double frustum_top,
           double frustum_near)
      : p(params), width(w), height(h), render_width(w), render_height(h),
        output{h * frustum_near / (frustum_top - frustum_bottom), w / 2.0,
               h * frustum_top / (frustum_top - frustum_bottom)},
        render(output), tracker(camera), developer(params, w, h), pool(params.threads), focus(params.focus_distance) {
    if (p.Distorts()) {
      warp = std::make_unique<LensWarp>(output, w, h, p.distortion, p.chromatic_aberration);
      if (!warp->valid()) return;
      // Marges symétriques d'un nombre entier de pixels : le centre de l'image ne bouge pas
      render_width = w + 2 * static_cast<int>(std::ceil(w * (warp->overscan() - 1) / 2));
      render_height = h + 2 * static_cast<int>(std::ceil(h * (warp->overscan() - 1) / 2));
      render.cx += (render_width - w) / 2.0;
      render.cy += (render_height - h) / 2.0;
    }
  }

  bool HasFocusBlur() const { return p.f_number > 0; }

  // Rayon du cercle de confusion d'un objet à l'infini, divisé par la vergence relative (px)
  double ConfusionScale() const {
    const double pitch = p.sensor_height / height, focal = output.focal * pitch;
    return focal * focal / (p.f_number * std::max(focus - focal, 1e-3)) / pitch / 2;
  }
};

// Adaptation exponentielle d'un réglage automatique
double Response(double elapsed, double time) { return time > 0 ? 1 - std::exp(-elapsed / time) : 1; }

}  // namespace
}  // namespace robot_devices

using robot_devices::Pipeline;

struct RdCameraInfo {
  int render_width, render_height;
  int accumulate, samples;
  double exposure_time, rolling_shutter;
};

// 1 si la caméra porte le plugin robot_devices.camera
ROBOT_DEVICES_API int rd_camera_exists(const mjModel* m, int camera) {
  return robot_devices::FindCameraInstance(m, camera) >= 0;
}

// Crée le traitement d'une caméra. En cas d'échec, renvoie nul et écrit la cause dans error
ROBOT_DEVICES_API Pipeline* rd_camera_create(const mjModel* m, int camera, int width, int height, double frustum_bottom,
                                             double frustum_top, double frustum_near, RdCameraInfo* info, char* error,
                                             int error_size) {
  const auto fail = [&](const char* message) {
    std::snprintf(error, error_size, "%s", message);
    return static_cast<Pipeline*>(nullptr);
  };
  const int instance = robot_devices::FindCameraInstance(m, camera);
  if (instance < 0) return fail("this camera has no robot_devices.camera plugin");
  if (width < 16 || height < 16) return fail("the image must be at least 16x16 pixels");
  robot_devices::Config config(m, instance, robot_devices::kCameraPlugin);
  auto params = robot_devices::CameraParams::Parse(config, m, instance);
  if (!config.ok()) return fail("invalid robot_devices.camera configuration");
  params.seed = robot_devices::ElementSeed(m, mjOBJ_CAMERA, camera, params.seed);
  auto pipeline = std::make_unique<Pipeline>(params, camera, width, height, frustum_bottom, frustum_top, frustum_near);
  if (pipeline->warp && !pipeline->warp->valid()) {
    return fail("the distortion coefficients cannot be inverted over the whole image");
  }
  *info = {pipeline->render_width, pipeline->render_height, params.accumulate, params.motion_samples,
           params.exposure_time,   params.rolling_shutter};
  return pipeline.release();
}

ROBOT_DEVICES_API void rd_camera_destroy(Pipeline* pipeline) { delete pipeline; }

// À appeler avant chaque rendu. Renvoie les images auxiliaires nécessaires (1 : profondeur, 2 : segmentation)
ROBOT_DEVICES_API int rd_camera_prepare(Pipeline* c, const mjModel* m, const mjData* d) {
  c->elapsed = c->frame ? std::max(0.0, d->time - c->last_time) : 1e9;  // les automatismes démarrent déjà réglés
  c->last_time = d->time;
  const double shutter = c->p.accumulate ? 0 : c->p.exposure_time + c->p.rolling_shutter;
  c->tracker.Update(m, d, c->render, c->render_width, c->render_height, shutter);
  int needs = c->HasFocusBlur() || c->tracker.moving() ? robot_devices::kNeedsDepth : 0;
  if (c->tracker.objects_moving()) needs |= robot_devices::kNeedsSegmentation;
  return needs;
}

// Mode accumulate : ajoute le rendu numéro `index` sur `count`, pris à l'instant (index + 0.5) / count de la durée
// totale pose + lecture. Chaque ligne ne garde que les instants où elle est exposée
ROBOT_DEVICES_API void rd_camera_accumulate(Pipeline* c, const uint8_t* image, int index, int count) {
  const size_t stride = 4 * static_cast<size_t>(c->render_width);
  if (index == 0) c->sum.assign(stride * c->render_height, 0.0f);
  const double exposure = c->p.exposure_time, rolling = c->p.rolling_shutter, span = exposure + rolling;
  const double begin = (static_cast<double>(index) / count - 0.5) * span, end = begin + span / count;
  c->pool.For(c->render_height, 32, [&](int first, int last) {
    for (int y = first; y < last; y++) {
      const double open = ((y + 0.5) / c->render_height - 0.5) * rolling - exposure / 2;
      const double overlap = std::min(end, open + exposure) - std::max(begin, open);
      // Sans temps de pose, chaque ligne vient d'un seul rendu
      const int only = std::clamp(static_cast<int>((open / span + 0.5) * count), 0, count - 1);
      const float weight =
          static_cast<float>(exposure > 0 ? std::max(0.0, overlap) / exposure : (index == only ? 1.0 : 0.0));
      if (weight == 0) continue;
      for (size_t i = y * stride; i < (y + 1) * stride; i++) c->sum[i] += weight * image[i];
    }
  });
}

// Transforme le rendu en image de caméra. `image` est nul en mode accumulate
ROBOT_DEVICES_API void rd_camera_process(Pipeline* c, const uint8_t* image, const float* depth,
                                         const uint8_t* segmentation, int small_width, int small_height,
                                         double near_plane, double far_plane, uint8_t* out, int channels) {
  using namespace robot_devices;
  const CameraParams& p = c->p;
  const size_t render_size = 4 * static_cast<size_t>(c->render_width) * c->render_height;
  if (!image) {
    c->averaged.resize(render_size);
    for (size_t i = 0; i < render_size; i++) {
      c->averaged[i] = static_cast<uint8_t>(std::min(255.0f, c->sum[i] + 0.5f));
    }
    image = c->averaged.data();
  }
  ConstImage current{image, c->render_width, c->render_height};

  if (depth) {
    // Même champ vertical que le rendu, sur la hauteur de l'image auxiliaire
    const double ratio = static_cast<double>(small_height) / c->render_height;
    const Pinhole small{c->render.focal * ratio, small_width / 2.0, c->render.cy * ratio};
    c->tracker.Fill(depth, segmentation, small_width, small_height, near_plane, far_plane, small, c->render, c->pool,
                    c->field);
    if (c->HasFocusBlur()) {
      if (p.autofocus) {
        // Vergence moyenne au centre de l'image
        double vergence = 0;
        int count = 0;
        for (int y = small_height * 9 / 20; y <= small_height * 11 / 20; y++) {
          for (int x = small_width * 9 / 20; x <= small_width * 11 / 20; x++, count++) vergence += 1 / c->field.At(x, y).depth;
        }
        const double blend = Response(c->elapsed, p.autofocus_time);
        c->focus = 1 / ((1 - blend) / c->focus + blend * std::max(vergence / count, 1e-6));
      }
      const float scale = static_cast<float>(c->ConfusionScale()), focus = static_cast<float>(c->focus);
      const float limit = c->height / 16.0f;
      for (BlurCell& cell : c->field.cells) cell.coc = std::min(limit, scale * std::abs(1 - focus / cell.depth));
    }
    // Déplacement borné pendant la pose et la lecture : au-delà, l'image n'est plus qu'une traînée
    const float fastest = static_cast<float>(c->height / 4.0 / std::max(1e-9, p.exposure_time + p.rolling_shutter));
    for (BlurCell& cell : c->field.cells) {
      const float speed = std::hypot(cell.vx, cell.vy);
      if (speed > fastest) {
        cell.vx *= fastest / speed;
        cell.vy *= fastest / speed;
      }
    }
    c->blurred.resize(render_size);
    const Image target{c->blurred.data(), c->render_width, c->render_height};
    if (c->blur.Apply(current, target, c->field, {p.exposure_time, p.rolling_shutter}, p.motion_samples, c->pool)) {
      current = target;
    }
  }

  if (c->warp) {
    c->warped.resize(4 * static_cast<size_t>(c->width) * c->height);
    const Image target{c->warped.data(), c->width, c->height};
    c->warp->Apply(current, target, c->pool);
    current = target;
  }

  if (p.Develops()) {
    double exposure = p.auto_exposure ? c->exposure : 1;
    double level = c->developer.Apply(current, out, channels, exposure, c->frame, c->pool);
    if (p.auto_exposure) {
      const auto adapt = [&](double blend) {
        const double wanted = c->exposure * p.ae_target / std::max(level, 0.01);
        c->exposure = std::clamp(c->exposure * std::pow(wanted / c->exposure, blend), 1 / p.ae_max_gain, p.ae_max_gain);
      };
      // Première image : réglage immédiat, en quelques essais à cause des zones saturées
      for (int i = 0; c->frame == 0 && i < 4; i++) {
        adapt(1);
        level = c->developer.Apply(current, out, channels, c->exposure, c->frame, c->pool);
      }
      if (c->frame) adapt(Response(c->elapsed, p.ae_time));
    }
  } else {
    CopyImage(current, out, channels, p.bgr, c->pool);
  }
  if (p.jpeg_quality > 0) c->jpeg.Apply(out, c->width, c->height, channels, p.bgr, p.jpeg_quality, c->pool);
  c->frame++;
}
