from pathlib import Path
import importlib.metadata as metadata
import shutil
import sys

ROOT=Path(__file__).parent
dest=ROOT/'licenses'
dest.mkdir(exist_ok=True)
for name in ['moderngl','glcontext','numpy','Pillow','pyinstaller']:
    dist=metadata.distribution(name)
    for f in dist.files:
        if any(k in str(f).lower() for k in ['license','copying']):
            target=dest/name/str(f)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(dist.locate_file(f),target)
shutil.copy2(Path(sys.base_prefix)/'LICENSE.txt',dest/'Python-LICENSE.txt')
(dest/'Pygame-and-SDL.txt').write_text('Pygame 2.6.1 is LGPL 2.1. SDL2 and its extensions use their respective upstream licenses.\nSource and notices: https://github.com/pygame/pygame/tree/2.6.1\nSDL: https://github.com/libsdl-org/SDL/tree/SDL2\nPygame source distributions: https://pypi.org/project/pygame/2.6.1/#files\nThis package uses the unmodified published Windows wheels.\n')
print('Runtime notices collected.')
