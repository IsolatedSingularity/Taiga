param([string]$Python = '')
$ErrorActionPreference = 'Stop'
$projectPath = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($Python)) {
    $venvPy = Join-Path $projectPath 'work\venv\Scripts\python.exe'
    $Python = if (Test-Path -LiteralPath $venvPy) { $venvPy } else { 'python' }
} elseif (Test-Path -LiteralPath $Python) {
    $Python = (Resolve-Path -LiteralPath $Python).Path
}
$buildRoot = Join-Path $projectPath 'work\build'
New-Item -ItemType Directory -Path $buildRoot -Force | Out-Null
$oldConfig = $env:PYINSTALLER_CONFIG_DIR
$env:PYINSTALLER_CONFIG_DIR = Join-Path $buildRoot 'cache'
Push-Location -LiteralPath $PSScriptRoot
try {
    & $Python -c "import sys,pygame,moderngl,numpy,PyInstaller; assert sys.version_info >= (3,12), 'Use Python 3.12+'"
    if ($LASTEXITCODE -ne 0) { throw 'The selected Python needs requirements-build.txt.' }
    & $Python -m PyInstaller --noconfirm --clean --onefile --windowed --name Snow --icon assets/textures/snow.ico --distpath "$buildRoot\dist" --workpath "$buildRoot\build" --specpath "$PSScriptRoot" --add-binary 'OpenAL32.dll;.' --add-data 'assets;assets' --add-data 'shaders;shaders' --exclude-module scipy --exclude-module matplotlib --exclude-module pandas --exclude-module tkinter --exclude-module PIL snow.py
    if ($LASTEXITCODE -ne 0) { throw 'Snow build failed.' }
    Write-Output "Built $buildRoot\dist\Snow.exe. Smoke-test this build before copying it over the root Snow.exe."
} finally {
    Pop-Location
    $env:PYINSTALLER_CONFIG_DIR = $oldConfig
}
