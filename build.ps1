# Compile la DLL et l'installe dans python/mujoco_robot_devices, pour le développement.
# Le dossier de build est hors du projet, qui peut se trouver dans un dossier synchronisé (OneDrive).
param([string]$BuildDir = "$env:LOCALAPPDATA\mujoco-robot-devices\build")
$ErrorActionPreference = "Stop"
cmake -S $PSScriptRoot -B $BuildDir -A x64
if ($LASTEXITCODE) { exit $LASTEXITCODE }
cmake --build $BuildDir --config Release --parallel
if ($LASTEXITCODE) { exit $LASTEXITCODE }
cmake --install $BuildDir --config Release --prefix "$PSScriptRoot\python"
exit $LASTEXITCODE
