"""Centralized asset and shader path helpers (works both from source and frozen PyInstaller _MEIPASS)."""
from __future__ import annotations
from pathlib import Path
import sys


def runtime_root() -> Path:
    return Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parent))


def home_root() -> Path:
    return Path(sys.executable).parent if getattr(sys, 'frozen', False) else Path(__file__).resolve().parent


def shaders_dir(root: Path | None = None) -> Path:
    r = root or runtime_root()
    return r / 'shaders'


def assets_dir(root: Path | None = None) -> Path:
    r = root or runtime_root()
    return r / 'assets'


def textures_dir(root: Path | None = None) -> Path:
    return assets_dir(root) / 'textures'


def fonts_dir(root: Path | None = None) -> Path:
    return assets_dir(root) / 'fonts'


def chars_dir(root: Path | None = None) -> Path:
    return assets_dir(root) / 'chars'


def audio_dir(category: str = '', root: Path | None = None) -> Path:
    base = assets_dir(root) / 'audio'
    return base / category if category else base
