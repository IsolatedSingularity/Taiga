"""Local preferences. Invalid files revert to bounded defaults without blocking startup."""
import json
import math
from pathlib import Path

DEFAULTS = {
    'master': .75,
    'wind': .8,
    'music': .32,
    'structures': .8,
    'piano': False,
    'sway': True,
    'monsters': False,
    'exposure': 1.,
    'sensitivity': 1.,
    'pixels': 2,
    'scale': 1.,
    'dither': 3,  # Constant crisp retro ordered Bayer dithering (14 color steps)
}
RANGES = {
    'master': (0., 1.),
    'wind': (0., 1.),
    'music': (0., 1.),
    'structures': (0., 1.),
    'exposure': (.75, 1.3),
    'sensitivity': (.4, 2.),
    'scale': (.5, 1.),
}


def sanitize(values):
    out = DEFAULTS.copy()
    if not isinstance(values, dict):
        return out
    for key, default in DEFAULTS.items():
        value = values.get(key, default)
        if isinstance(default, bool):
            if isinstance(value, bool):
                out[key] = value
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            if key == 'pixels':
                out[key] = int(value) if value in (1, 2, 3) else default
            elif key == 'dither':
                out[key] = int(value) if value in (0, 1, 2, 3) else default
            elif key in RANGES:
                out[key] = max(RANGES[key][0], min(RANGES[key][1], float(value)))
    return out


def load(path):
    try:
        return sanitize(json.loads(Path(path).read_text(encoding='utf-8')))
    except (OSError, ValueError):
        return DEFAULTS.copy()


def save(path, values):
    path = Path(path)
    try:
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(sanitize(values), indent=2), encoding='utf-8')
        temp.replace(path)
        return True
    except OSError:
        return False
