# One-time setup of GarmentFit Studio on a new computer.
# Usage, from any folder:  powershell -ExecutionPolicy Bypass -File <repo>\Tools\GarmentFitStudio\setup_pc.ps1 [-Python C:\Python312\python.exe] [-SkipTests]
param([string]$Python = "", [switch]$SkipTests)
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$tools = Split-Path -Parent $here
if (-not $Python) {
    foreach ($c in @("C:\Python312\python.exe", "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe")) { if (Test-Path $c) { $Python = $c; break } }
    if (-not $Python) { try { $Python = (& py -3.12 -c "import sys; print(sys.executable)") } catch {} }
}
if (-not $Python -or -not (Test-Path $Python)) { throw "Python 3.12 not found. Install it from python.org (64-bit) or pass -Python <path to python.exe>." }
Write-Host "Python: $Python ($(& $Python --version))"

# 1) GarmentFit Studio (the new tool: garmentfit/, scratch/cc_to_mh_outfit.py, scratch/mh_mask.py ...)
$venv = Join-Path $here ".venv"
if (-not (Test-Path "$venv\Scripts\python.exe")) { & $Python -m venv $venv }
& "$venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
& "$venv\Scripts\python.exe" -m pip install -r (Join-Path $here "requirements-lock.txt") --quiet
& "$venv\Scripts\python.exe" -m pip install pytest --quiet
& "$venv\Scripts\python.exe" -c "import numpy, scipy, trimesh, embreex, ufbx, cv2, PySide6; print('GarmentFit Studio packages OK')"


if (-not $SkipTests) {
    Push-Location $here
    & "$venv\Scripts\python.exe" -m pytest tests -q -m "not slow" -p no:cacheprovider
    Pop-Location
}
Write-Host "Done. App: $venv\Scripts\python.exe -m garmentfit.app.main   Command line: $venv\Scripts\python.exe -m garmentfit.cli --help   (see README.md)"
