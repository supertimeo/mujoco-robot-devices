# CLAUDE.md

Consignes pour Claude Code dans ce dépôt.

## Projet

Plugin MuJoCo en C++ (`mujoco-robot-devices`) : caméra réaliste, lidar, radar et ultrasons, ventouse et pompe,
servomoteur, moteur pas à pas, moteur DC à codeur. Tout se règle dans le MJCF ou avec `MjSpec`. Un petit paquet Python
charge la DLL. Le [README](README.md) décrit chaque réglage : c'est la documentation de référence.

Windows x64, processeur avec AVX2, Python 3.13 ou plus récent, MuJoCo `>=4.0.1,<4.1`. Le dépôt est public.

## Règles

- **Langue** : répondre en français. Identifiants et chaînes (messages d'erreur compris) en anglais ; commentaires,
  docstrings et README en français.
- **Aucune API inventée** : vérifier dans la documentation officielle ou dans les en-têtes de MuJoCo 4.0.1
  (`site-packages/mujoco/include/mujoco`).
- **En cas de doute, demander.** Si une demande n'est pas réalisable telle quelle, le dire au lieu de la contourner.
- **Python** : seulement par PowerShell, avec un environnement virtuel. Jamais depuis bash ou WSL.
- **Commits** : message en français, sans ligne d'attribution (`Co-Authored-By` ou autre).
- **Dépôt public** : ni chemin personnel, ni adresse mail, ni image d'un projet privé.
- **Chiffres** : donner les performances réellement mesurées, même si l'objectif est manqué.

## Commandes (PowerShell)

L'environnement de développement et le dossier de build sont dans `%LOCALAPPDATA%\mujoco-robot-devices`, hors du dépôt.

```powershell
# Compiler la DLL et la copier dans python/mujoco_robot_devices
powershell -ExecutionPolicy Bypass -File build.ps1

# Lancer les tests sur le code du dépôt
$env:PYTHONPATH = "python"
$python = "$env:LOCALAPPDATA\mujoco-robot-devices\venv\Scripts\python.exe"
& $python -m pytest -q
& $python -m pytest -q tests/test_lidar.py   # un seul fichier

# Construire le wheel
uv build --wheel --out-dir "$env:LOCALAPPDATA\mujoco-robot-devices\dist"
```

Toujours recompiler après une modification du C++ : les tests utilisent la DLL copiée. La CI ignore
`tests/test_rendering.py`, qui a besoin d'une carte graphique : il faut le lancer sur le PC.

## Organisation

| Dossier | Contenu |
|---|---|
| `src/common/` | lecture des réglages (`Config`), enregistrement des plugins (`RegisterDevice`), hasard |
| `src/sensors/`, `src/actuators/` | un fichier par appareil |
| `src/actuators/shaft.h` | couplage stable entre un moteur raide et MuJoCo |
| `src/imaging/` | traitement d'image de la caméra et son API C |
| `python/mujoco_robot_devices/` | chargement de la DLL, `spec.py` (`add_...` pour `MjSpec`), `rendering.py` (caméra), `interrupts.py` (codeur) |

**Caméra** : un plugin MuJoCo ne peut pas modifier un rendu. `sensors/camera.cc` ne fait que porter les réglages ;
`rendering.py` remplace les classes de `mujoco.rendering.filament` et appelle le C++ par `ctypes`.

## Conventions

- **Réglages** : valeur invalide ou clé inconnue = compilation du modèle refusée, avec la raison (`Config::Fail`). Tout
  bruit ou défaut vaut 0 par défaut.
- **État** : tout ce qui dure d'un pas à l'autre va dans `plugin_state`. `Compute` calcule, `Advance` valide. Restaurer un
  état doit redonner exactement la même suite.
- **Hasard** : sans état, avec `Random(graine, échantillon, élément)`. La graine passe par `ElementSeed`, pour que deux
  appareils identiques diffèrent. L'appeler dans le constructeur, pas dans `Parse`.
- **Écarts de fabrication** : `ManufacturingError`, fixe par appareil ; le réglage donne l'écart maximal.
- **Moteurs** : commandés dans leur unité naturelle (angle pour le servo, impulsions pour le pas à pas). Aucun gain PID
  exposé.
- **Caméra** : la vitesse passe avant le réalisme. Un effet à 0 ne coûte rien, et une caméra sans plugin garde le rendu
  officiel. Mesurer en 1920x1080 après toute modification de `src/imaging/`.

## Pièges connus

- RK4 rappelle `Compute` à des instants intermédiaires, sans recalculer les capteurs : ne pas y prendre la position pour
  celle du début du pas.
- Code Python appelé depuis le C++ (`interrupts.py`) : seulement dans `Advance`, une fois l'état enregistré.
- `powershell -File script.ps1 "-m pytest"` avale l'argument et ouvre un Python qui attend une saisie.
- Filament : deux `ModelScene` dans un même contexte font planter le processus, et une scène doit être libérée avant son
  contexte.
- Rayons : exclure le corps porteur avec `ExcludedBody`, qui gère aussi les sites fixés au monde.
- Couple d'un moteur : passer par `Shaft`. Un couple figé pendant un pas de 2 ms rend un servo ou un pas à pas instable.
- La force de la ventouse est une force passive : elle disparaît si `spring` et `damper` sont tous deux désactivés.

## Ajouter un appareil

1. Créer `src/sensors/` ou `src/actuators/<nom>.cc` sur le modèle d'un appareil existant (contrat dans
   `src/common/device.h`). CMake trouve le fichier tout seul.
2. Déclarer et appeler sa fonction `Register...` dans `src/register.cc`.
3. Ajouter sa fonction `add_...` dans `spec.py` et l'exporter dans `__init__.py`.
4. Écrire `tests/test_<nom>.py` : valeurs théoriques, réglages invalides, restauration de l'état.
5. Compléter le README : tableau d'accueil, section avec tous les réglages, écarts de fabrication s'il y en a.

## Publier une version

1. Changer `version` dans `pyproject.toml` et le nom du wheel dans le README.
2. Construire le wheel, l'installer dans un environnement vierge, y lancer tous les tests et les exemples.
3. Pousser, attendre que la CI soit verte, puis créer la release GitHub `vX.Y.Z` avec ce wheel.
