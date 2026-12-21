$ErrorActionPreference = 'Stop'
# Run from this source directory using Python 3.12 with requirements-build.txt installed.
python -m PyInstaller --noconfirm --clean --onefile --windowed --name Snow --icon assets/snow.ico --add-data 'assets;assets' --add-data 'scene.vert;.' --add-data 'scene.frag;.' --add-data 'terrain.glsl;.' --add-data 'flakes.vert;.' --add-data 'flakes.frag;.' --add-data 'present.frag;.' --exclude-module scipy --exclude-module matplotlib --exclude-module pandas --exclude-module tkinter snow.py
if ($LASTEXITCODE -ne 0) { throw 'Snow build failed.' }
