# mujoco-robot-devices

Capteurs et actionneurs réalistes pour [MuJoCo](https://github.com/google-deepmind/mujoco), écrits en C++ et réglables
dans le MJCF ou avec `MjSpec`.

![Effets de la caméra](docs/images/camera.png)

| Appareil | Plugin | Commande / mesure |
|---|---|---|
| [Caméra réaliste](#caméra) | `robot_devices.camera` | bruit, mise au point, flou de mouvement, distorsion, etc. |
| [Lidar](#lidar) | `robot_devices.lidar` | distances (et intensités) d'un balayage |
| [Radar, ultrasons](#radar-et-télémètre-à-ultrasons) | `robot_devices.radar` | cibles, carte distance-vitesse, ou distance la plus courte |
| [Ventouse et pompe](#ventouse-et-pompe) | `robot_devices.suction` | puissance de la pompe ; dépression, étanchéité, force |
| [Servomoteur](#servomoteur) | `robot_devices.servo` | angle cible |
| [Moteur pas à pas](#moteur-pas-à-pas) | `robot_devices.stepper` | nombre de pas ; pas réalisés et perdus |
| [Moteur DC à codeur](#moteur-dc-à-codeur) | `robot_devices.dc_encoder` | tension ; impulsions du codeur, avec [interruptions](#interruptions) |

## Installation

Il faut Windows x64, Python 3.13 ou plus récent, MuJoCo 4.0.1 ou une version 4.0 plus récente, et un processeur avec AVX2.

Télécharger le wheel de la [dernière version](https://github.com/supertimeo/mujoco-robot-devices/releases/latest), puis :

```
pip install mujoco_robot_devices-0.3.0-py3-none-win_amd64.whl
```

La DLL lit directement les structures internes de MuJoCo : le paquet refuse de se charger avec une autre version que 4.0.

## Utilisation

Importer le paquet suffit pour que MuJoCo connaisse les plugins :

```python
import mujoco
import mujoco_robot_devices

model = mujoco.MjModel.from_xml_path("robot.xml")
```

Dans le MJCF, chaque plugin utilisé est déclaré dans `<extension>`. Un capteur porte ses réglages directement :

```xml
<extension><plugin plugin="robot_devices.lidar"/></extension>
<sensor>
  <plugin name="lidar" plugin="robot_devices.lidar" objtype="site" objname="lidar">
    <config key="samples" value="360"/>
  </plugin>
</sensor>
```

Un actionneur et son capteur partagent une **instance** :

```xml
<extension>
  <plugin plugin="robot_devices.stepper">
    <instance name="motor"><config key="microsteps" value="16"/></instance>
  </plugin>
</extension>
<actuator><plugin name="motor" instance="motor" joint="axis"/></actuator>
<sensor><plugin name="steps" instance="motor"/></sensor>
```

Avec `MjSpec`, une fonction par appareil, avec les mêmes noms de réglages :

```python
import mujoco_robot_devices as devices

devices.add_lidar(spec, "lidar", site="lidar", samples=360, noise_abs=0.01)
devices.add_radar(spec, "radar", site="front", output="targets", fov=(60, 20))
devices.add_suction_cup(spec, "pump", site="cup", sensor="vacuum", max_vacuum=60000)
devices.add_servo(spec, "servo", joint="elbow", unit="deg", stall_torque=1.0)
devices.add_stepper(spec, "motor", joint="axis", sensor="steps", microsteps=16)
devices.add_dc_encoder(spec, "wheel", joint="wheel", sensor="encoder", pulses_per_revolution=11)
devices.add_camera_effects(spec, "camera", preset="webcam")
```

Une clé inconnue ou une valeur invalide fait échouer la compilation du modèle, avec la raison en avertissement.
Le hasard dépend uniquement de `seed` et du nom de l'appareil : deux simulations identiques donnent les mêmes mesures.

Pour ouvrir un modèle dans la fenêtre 3D de MuJoCo :

```
python -c "import mujoco_robot_devices, mujoco.viewer; mujoco.viewer.launch_from_path('robot.xml')"
```

Exemples complets dans [`examples/`](examples) : `devices.py` (tous les appareils en MJCF), `mjspec_robot.py` (robot à deux
roues), `interrupt.py` (code exécuté à chaque impulsion du codeur), `camera.py` (l'image ci-dessus).

## Écarts de fabrication et incertitudes

Deux moteurs du même modèle ne tournent jamais exactement à la même vitesse, et un capteur a une erreur constante en plus
de son bruit. Ces défauts se règlent sur chaque appareil, et valent tous 0 par défaut :

| Appareil | Réglage | Effet | Ordre de grandeur réel |
|---|---|---|---|
| Moteur DC | `tolerance` | vitesse et couple différents de la fiche technique | jusqu'à 0.2 : [±20 % sur la vitesse à vide](https://www.pololu.com/file/0J1829/pololu-25d-metal-gearmotors.pdf) |
| Moteur DC | `pulse_error` | impulsions du codeur irrégulières | selon le codeur |
| Servomoteur | `tolerance` | vitesse et couple | selon le modèle |
| Servomoteur | `angle_error` | angle atteint différent de l'angle demandé | environ 1 degré |
| Pas à pas | `step_error` | chaque pas est un peu trop long ou trop court, sans cumul | 0.05 (±5 % d'un pas) |
| Pas à pas | `tolerance` | couple de maintien | selon le modèle |
| Ventouse | `tolerance` | vide maximal et débit de la pompe | selon le modèle |
| Ventouse | `vacuum_bias`, `vacuum_noise` | erreur constante et bruit de la dépression mesurée | [±1725 Pa](https://www.st.com/resource/en/datasheet/mpxv6115v6.pdf) d'erreur constante |
| Lidar, radar | `bias_abs`, `bias_rel` | erreur constante de distance, fixe et proportionnelle | LD19 : [±45 mm, plus 10 mm de bruit](https://botland.com.pl/img/art/inne/21991_Karta%20katalogowa.pdf) |

- Chaque valeur est un **écart maximal**. L'écart réel de chaque appareil est tiré au hasard dans cette limite, plus souvent
  petit que grand, puis ne change plus.
- Le tirage dépend de `seed` et du **nom** de l'actionneur ou du capteur : `left` et `right` sont donc différents sans rien
  régler de plus. Changer `seed` revient à changer d'exemplaire, pour vérifier qu'un programme marche avec d'autres moteurs.
- Un moteur pas à pas ne tourne pas à une mauvaise vitesse : il suit exactement les impulsions reçues, ou il perd des pas.
  Son défaut réel est la position de chaque pas.
- Restent exacts, car aucun capteur réel ne les donne : l'étanchéité et la force de la ventouse, et la mesure du pas à pas.

```python
devices.add_dc_encoder(spec, "left", joint="left", sensor="left_encoder", tolerance=0.05)
devices.add_dc_encoder(spec, "right", joint="right", sensor="right_encoder", tolerance=0.05)
```

## Caméra

MuJoCo ne laisse pas un plugin modifier un rendu. Les réglages sont donc écrits dans le modèle, sur une caméra
existante, et appliqués par des classes de rendu qui remplacent celles de MuJoCo (rendu Filament, `mujoco.mjrf`) :

```xml
<extension><plugin plugin="robot_devices.camera"/></extension>
<sensor>
  <plugin name="effects" plugin="robot_devices.camera" objtype="camera" objname="camera">
    <config key="exposure_time" value="0.01"/>
    <config key="f_number" value="2"/>
  </plugin>
</sensor>
```

```python
# Avant
from mujoco.rendering.filament.model_scene import ModelScene
from mujoco.rendering.filament.renderer import Renderer, View

# Après : le reste du code de rendu ne change pas
from mujoco_robot_devices.rendering import ModelScene, Renderer, View
```

Une caméra sans plugin est rendue exactement comme avant. Tous les effets sont désactivés par défaut.
`preset="webcam"` part de valeurs plausibles pour une webcam 1080p ; les autres clés écrites restent prioritaires.

| Réglage | Défaut | `webcam` | Rôle |
|---|---|---|---|
| `f_number` | 0 | 2 | ouverture ; 0 : tout est net |
| `focus_distance` | 1 | 1 | distance de netteté (m) |
| `sensor_height` | 0.003 | 0.003 | hauteur du capteur (m) : plus il est grand, plus le flou de mise au point est fort |
| `autofocus`, `autofocus_time` | 0, 0.3 | 0, 0.3 | mise au point sur le centre de l'image ; temps de réponse (s) |
| `lens_blur` | 0 | 0.5 | flou fixe de l'objectif, écart-type (px) |
| `distortion` | 0 0 0 0 0 | 0 0 0 0 0 | `k1 k2 p1 p2 k3`, même convention qu'OpenCV |
| `chromatic_aberration` | 0 | 0 | écart de grandissement du rouge et du bleu (0.001 : léger) |
| `vignetting` | 0 | 0.2 | perte de lumière dans les coins (0 à 1) |
| `exposure_time` | 0 | 0.01 | temps de pose (s) : longueur du flou de mouvement |
| `rolling_shutter` | 0 | 0.02 | durée de lecture de l'image, de la première à la dernière ligne (s) |
| `motion_blur` | vector | vector | `vector` : rapide ; `accumulate` : moyenne de vrais rendus, très lent, pour comparer |
| `motion_samples` | 16 | 16 | échantillons du flou, ou nombre de rendus en mode `accumulate` |
| `full_well` | 0 | 8000 | électrons d'un pixel blanc ; plus il est petit, plus il y a de bruit. 0 : aucun bruit |
| `read_noise` | 0 | 4 | bruit de lecture (électrons), visible dans les zones sombres |
| `gain` | 1 | 2 | amplification : augmente le bruit sans changer la luminosité |
| `fixed_noise` | 0 | 0.005 | écart relatif de sensibilité entre pixels, identique à chaque image |
| `dead_pixels` | 0 | 0 | proportion de pixels bloqués |
| `bayer` | 0 | 1 | matrice de couleurs RGGB et dématriçage |
| `brightness` | 1 | 1 | luminosité |
| `auto_exposure` | 0 | 0 | exposition automatique, avec `ae_target` (0.45), `ae_time` (0.3 s) et `ae_max_gain` (8) |
| `white_balance` | 1 1 1 | 1 1 1 | gains du rouge, du vert et du bleu |
| `gamma` | 1 | 1 | courbe de sortie ; 1 garde les valeurs du rendu |
| `sharpness` | 0 | 0.4 | accentuation des contours |
| `jpeg_quality` | 0 | 0 | défauts de compression JPEG (1 à 100) ; 0 : aucun |
| `channel_order` | rgb | rgb | `bgr` : ordre d'OpenCV, sans conversion à faire ensuite |
| `seed`, `threads` | 0, 0 | 0, 0 | graine du bruit ; nombre de threads (0 : tous) |

À savoir :
- Le temps vient de `data.time` et le mouvement des positions de deux images successives : il faut donc copier l'état
  complet (temps compris) si le rendu se fait dans un autre processus.
- Le bruit de lecture en niveaux de gris (0 à 255) vaut environ `255 * gain * read_noise / full_well`.
- La matrice de caméra d'une image avec `distortion` est celle d'une caméra centrée, de focale
  `hauteur / 2 / tan(fovy / 2)` pixels.
- Le flou `vector` est une approximation : de petits défauts peuvent apparaître au bord d'objets très rapides.
- Une caméra avec effets doit remplir toute sa cible (`viewport` complet) et ne peut pas être orthographique.

### Coût

Mesuré en 1920x1080 sur un portable modeste (Intel i3-10110U, 2 cœurs, carte graphique intégrée), avec une caméra
fixe au-dessus d'un robot. Temps total par image, rendu compris :

| Réglages | Scène immobile | Robot en mouvement |
|---|---|---|
| rendu officiel seul | 8,3 ms | 8,2 ms |
| bruit et flou d'objectif | 13,3 ms | 13,1 ms |
| mise au point | 17,5 ms | 17,1 ms |
| flou de mouvement | 9,6 ms | 18,4 ms |
| `preset="webcam"` | 20,7 ms | 25,6 ms |

Si la caméra elle-même bouge, toute l'image est floue et le coût augmente : compter environ 10 à 30 ms de plus.

### Migrer un simulateur existant

1. Changer les deux imports ci-dessus.
2. Ajouter les effets au modèle, avant la compilation :
   ```python
   devices.add_camera_effects(spec, "camera", lens_blur=0.5, full_well=4000, read_noise=63)
   ```
   Ces valeurs donnent un flou d'écart-type 0,5 px et un bruit d'écart-type 4 niveaux environ dans les zones sombres.
3. Supprimer le code de bruit et de flou. S'il convertissait aussi l'image en BGR, le remplacer par
   `cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)`, ou bien utiliser `channel_order="bgr"` avec une cible
   `PIXEL_FORMAT_RGB8` de forme `(hauteur, largeur, 3)` : l'image est alors directement utilisable par OpenCV.

## Lidar

Attaché à un site : X vers l'avant, Z vers le haut. La mesure est un tableau `[canal][échantillon]`, avec `-1` sans écho.
Avec `output="distance intensity"`, toutes les distances viennent d'abord, puis toutes les intensités.

| Réglage | Défaut | Rôle |
|---|---|---|
| `samples`, `horizontal_fov` | 360, 360 | mesures par tour et champ horizontal (degrés) |
| `channels`, `vertical_fov` | 1, `0 0` | nappes, et angles de la première et de la dernière (degrés) |
| `rate` | 10 | tours par seconde |
| `mode` | rolling | `rolling` : balayage progressif, déformé si le robot bouge ; `snapshot` : tout d'un coup |
| `direction` | ccw | sens de rotation, `ccw` ou `cw` |
| `range_min`, `range_max` | 0.05, 12 | portée (m) |
| `range_dark` | 0 | portée sur une surface sombre, à 10 % de réflectivité (m) ; 0 : ignorer la couleur |
| `noise_abs`, `noise_rel` | 0, 0 | bruit fixe (m) et proportionnel à la distance |
| `bias_abs`, `bias_rel` | 0, 0 | erreur constante maximale, fixe (m) et proportionnelle à la distance |
| `resolution`, `dropout` | 0, 0 | pas de mesure (m) ; proportion de mesures perdues |
| `output` | distance | `distance` ou `distance intensity` |
| `geom_groups` | 1 1 1 1 1 1 | groupes de géométries visibles |
| `seed` | 0 | graine du bruit |

## Radar et télémètre à ultrasons

Attaché à un site, comme le lidar. `output` choisit la mesure :

- `targets` : nombre de cibles, puis pour chaque emplacement distance (m), azimut et élévation (rad), vitesse radiale
  (m/s, positive si la cible s'éloigne) et signal (dB) ;
- `range_doppler` : puissance (dB) en tableau `[distance][vitesse]` ;
- `nearest` : la distance la plus courte seule, `-1` sans écho.

| Réglage | Défaut | Rôle |
|---|---|---|
| `fov`, `rays` | `60 20`, `41 15` | champ et nombre de rayons, horizontal et vertical |
| `rate` | 20 | mesures par seconde |
| `range_min`, `range_max`, `range_resolution` | 0.1, 10, 0.05 | portée et résolution (m) |
| `velocity_max`, `velocity_resolution` | 5, 0.1 | vitesse maximale (repliée au-delà) et résolution (m/s) |
| `angle_resolution` | 15 | écart à partir duquel deux cibles sont séparées (degrés) |
| `range_noise`, `velocity_noise`, `angle_noise` | 0, 0, 0 | bruits (m, m/s, degrés) |
| `bias_abs`, `bias_rel` | 0, 0 | erreur constante maximale de distance, fixe (m) et proportionnelle |
| `snr_ref`, `threshold` | 40, 10 | signal de référence et seuil de détection (dB) |
| `specular_exponent`, `max_incidence` | 2, 90 | perte de signal sur une surface inclinée ; angle au-delà duquel il n'y a plus d'écho |
| `max_targets`, `min_velocity` | 8, 0 | nombre maximal de cibles ; vitesse minimale (m/s) pour ignorer le décor |
| `geom_groups`, `seed` | 1 1 1 1 1 1, 0 | comme le lidar |

Télémètre HC-SR04 :

```python
devices.add_radar(
    spec, "ultrasonic", site="front", output="nearest", fov=(30, 30), rays=(21, 21),
    range_min=0.02, range_max=4, range_resolution=0.003, max_incidence=25, rate=16,
)
```

## Ventouse et pompe

L'actionneur s'attache à un site placé au centre de la lèvre, **axe Z vers l'objet**. `ctrl` de 0 à 1 règle la pompe,
une valeur négative ouvre la vanne de mise à l'air. À `ctrl = 0`, le vide tient tant que le joint ne fuit pas.
La mesure donne la dépression (Pa), l'étanchéité (0 à 1) et la force (N).

La force maximale vaut `max_vacuum` x surface : une ventouse de 30 mm à 60 kPa tient environ 42 N. Un mouvement brusque
ou un contact partiel fait lâcher l'objet.

| Réglage | Défaut | Rôle |
|---|---|---|
| `diameter` | 0.03 | diamètre de la lèvre (m) |
| `max_vacuum` | 60000 | dépression maximale de la pompe (Pa) |
| `flow` | 5 | débit de la pompe à vide nul (L/min) |
| `volume` | 10 | volume d'air du circuit (mL) |
| `leak` | 0.05 | fuite permanente (L/min) |
| `orifice` | 0.003 | diamètre du passage d'air quand la lèvre est ouverte (m) |
| `seal_distance`, `rim_rays` | 0.002, 12 | distance de contact de la lèvre (m) et points testés autour d'elle |
| `tolerance` | 0 | écart maximal du vide et du débit de la pompe (0.1 : ±10 %) |
| `vacuum_bias`, `vacuum_noise` | 0, 0 | dépression mesurée : erreur constante maximale et écart-type du bruit (Pa) |
| `seed` | 0 | graine des défauts et du bruit |

La force est calculée avec les forces passives de MuJoCo : elle disparaît si l'on désactive à la fois `spring` et `damper`
dans `<option><flag/></option>`.

## Servomoteur

`ctrl` est l'**angle cible**. L'asservissement est interne, comme dans un vrai servo : il n'y a aucun gain à régler,
seulement les valeurs de la fiche technique.

| Réglage | Défaut | Rôle |
|---|---|---|
| `unit` | rad | unité de `ctrl` : `rad`, `deg` ou `us` (largeur d'impulsion) |
| `stall_torque` | 1 | couple de blocage (N.m) |
| `time_60deg` | 0.15 | temps pour tourner de 60 degrés à vide (s) |
| `range`, `pulse_range` | `-90 90`, `500 2500` | plage (degrés) et impulsions correspondantes (µs) |
| `deadband` | 0.5 | zone morte totale (degrés) |
| `resolution` | 0 | plus petit pas de commande (degrés) |
| `backlash` | 0 | jeu des engrenages (degrés). Sans frottement sur l'articulation, le servo oscille dans ce jeu |
| `update_rate` | 50 | trames de commande par seconde ; 0 : continu |
| `full_power_error` | 5 | écart à partir duquel le moteur est à pleine puissance (degrés) |
| `tolerance` | 0 | écart maximal de vitesse et de couple (0.1 : ±10 %) |
| `angle_error` | 0 | erreur maximale de l'angle atteint (degrés) : centre décalé et course mal réglée |
| `seed` | 0 | graine des défauts |

## Moteur pas à pas

`ctrl` est un **nombre d'impulsions** (micro-pas) depuis la mise sous tension, ou des impulsions par seconde avec
`input="velocity"`. Le moteur est en boucle ouverte : trop chargé ou trop brusqué, il décroche et perd des pas par
multiples de 4, comme un vrai. La mesure donne les impulsions commandées, les impulsions réalisées et les pas entiers perdus.

| Réglage | Défaut | Rôle |
|---|---|---|
| `steps_per_revolution`, `microsteps` | 200, 1 | pas par tour ; micro-pas par pas |
| `holding_torque`, `detent_torque` | 0.4, 0 | couple de maintien ; couple résiduel sans courant (N.m) |
| `corner_speed` | 0 | vitesse à partir de laquelle le couple chute (tr/s) ; 0 : couple constant |
| `max_speed`, `acceleration` | 0, 0 | rampe du driver (impulsions/s, impulsions/s²) ; 0 : sans limite |
| `damping_ratio` | 0.1 | amortissement du rotor ; trop faible, il entre en résonance et perd des pas |
| `input` | position | `position` ou `velocity` |
| `step_error` | 0 | erreur maximale de chaque pas, en fraction de pas ; un tour complet reste exact |
| `tolerance` | 0 | écart maximal des couples (0.1 : ±10 %) |
| `seed` | 0 | graine des défauts |

L'articulation doit avoir une `armature` réaliste (inertie du rotor, environ 5e-6 kg.m² pour un NEMA 17).

## Moteur DC à codeur

`ctrl` va de -1 à 1, ou est une tension avec `input="voltage"`. Le codeur envoie une impulsion tous les 1/n tours. La
mesure donne les **impulsions émises pendant le pas** et leur **total**. Plusieurs impulsions peuvent tomber dans un même pas.

| Réglage | Défaut | Rôle |
|---|---|---|
| `stall_torque`, `no_load_rpm` | 1, 300 | couple de blocage (N.m) et vitesse à vide (tr/min), sur l'arbre de sortie |
| `input`, `nominal_voltage`, `max_voltage` | normalized, 12, 12 | type de commande ; tensions nominale et maximale (V) |
| `pulses_per_revolution` | 11 | n, impulsions par tour du codeur |
| `encoder_ratio` | 1 | tours du codeur par tour de sortie : la réduction, si le codeur est sur l'arbre moteur |
| `channels` | 2 | 2 : impulsions signées selon le sens ; 1 : le sens est inconnu |
| `tolerance` | 0 | écart maximal de vitesse et de couple (0.05 : ±5 %) |
| `pulse_error` | 0 | irrégularité maximale des impulsions, en fraction d'intervalle (0 à 0.45) ; aucune n'est perdue |
| `seed` | 0 | graine des défauts |

### Interruptions

Une fonction Python peut être exécutée à chaque impulsion, comme avec `attachInterrupt` sur un Arduino :

```python
count = 0

def on_pulse(pulse):
    global count
    count += pulse.direction

devices.attach_interrupt(data, "left", on_pulse)  # "left" : nom de l'actionneur
mujoco.mj_step(model, data, 1000)                 # on_pulse s'exécute pendant cet appel
devices.detach_interrupt(data, "left")
```

`pulse.direction` vaut 1 ou -1 (toujours 1 avec `channels=1`). `pulse.time` est l'instant de l'impulsion en secondes,
calculé à l'intérieur du pas : l'écart entre deux impulsions donne la vitesse, même s'il y en a plusieurs par pas.

Ce n'est pas une interruption du processeur : la simulation s'arrête, appelle la fonction, puis reprend.

- La fonction ne s'exécute que **pendant `mj_step`** : elle n'interrompt pas le reste du programme.
- Elle doit être courte, car la simulation l'attend. Elle peut lire `data` et écrire dans `data.ctrl`, mais ne doit ni faire
  avancer ni réinitialiser la simulation.
- Une impulsion est signalée un à deux pas de simulation après son passage (2 à 4 ms avec un pas de 2 ms).
- Dans un même pas, les moteurs sont traités l'un après l'autre : seul `pulse.time` donne l'ordre exact entre deux moteurs.
- Il y a un appel par impulsion, comme le mode `RISING`. Pour compter aussi les fronts descendants (`CHANGE`), doubler
  `pulses_per_revolution`.
- Une erreur dans la fonction est affichée, mais n'arrête pas la simulation.
- L'interruption est liée à `data` : elle reste après `mj_resetData`, mais il faut la rattacher à un nouveau `MjData`.

## Compiler

Il faut Visual Studio avec les outils C++ et CMake. Le SDK de MuJoCo est téléchargé et vérifié automatiquement.

```
powershell -File build.ps1
pip install "mujoco>=4.0.1,<4.1" pytest opencv-python
$env:PYTHONPATH = "python"
python -m pytest
```

Les tests qui ont besoin d'une carte graphique sont ignorés quand la variable `CI` est définie.

## Licence

[MIT](LICENSE)
