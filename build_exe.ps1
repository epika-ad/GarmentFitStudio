# Build GarmentFit Studio as a Windows program: dist\GarmentFitStudio\GarmentFitStudio.exe (the app) and gfit.exe (command line).
# Needs the .venv from setup_pc.ps1. Usage: powershell -ExecutionPolicy Bypass -File build_exe.ps1 [-Zip] [-Shortcut]
param([switch]$Zip, [switch]$Shortcut)
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = Join-Path $here ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Run setup_pc.ps1 first (no .venv)." }
Push-Location $here
try {
    & $py -m pip install "pyinstaller==6.22.3" --quiet
    & $py packaging\make_icon.py | Out-Null
    & $py -m PyInstaller --noconfirm --clean --distpath dist --workpath build packaging\GarmentFitStudio.spec
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
    $out = Join-Path $here "dist\GarmentFitStudio"
    & (Join-Path $out "gfit.exe") --version
    if ($Shortcut) {
        $ws = New-Object -ComObject WScript.Shell
        foreach ($dir in @($here, [Environment]::GetFolderPath("Desktop"))) {
            $s = $ws.CreateShortcut((Join-Path $dir "GarmentFit Studio.lnk")); $s.TargetPath = Join-Path $out "GarmentFitStudio.exe"
            $s.WorkingDirectory = $out; $s.IconLocation = (Join-Path $out "GarmentFitStudio.exe") + ",0"; $s.Save()
        }
    }
    if ($Zip) { Compress-Archive -Path $out -DestinationPath (Join-Path $here "dist\GarmentFitStudio-2.0.0-win64.zip") -Force }
    $mb = [int]((Get-ChildItem $out -Recurse | Measure-Object Length -Sum).Sum / 1MB)
    Write-Host "Built $out ($mb MB)"
} finally { Pop-Location }
