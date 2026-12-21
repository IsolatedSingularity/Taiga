"""Six distinct, smoothly morphable winter weather & lighting settings."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from world import slow_noise, smooth


@dataclass(frozen=True)
class WeatherPreset:
    name: str
    description: str
    sun_elevation_deg: float
    sun_azimuth_rad: float
    overcast: float          # 0 = clear sky, 1 = dense overcast / whiteout
    snowfall: float          # 0 = clear dry air, 1 = heavy snowfall
    wind_boost: float        # 0 = calm/still, 1 = fierce blizzard wind
    calm_override: float     # 1 = forces very calm hushed air (Quiet Snowfall)
    ground_drift: float      # 0..1 near-ground wind spindrift intensity
    rain: float              # 0..1 cold rain / thaw
    ice_fog: float           # 0..1 valley ice fog density
    halo_strength: float     # 0..1 22-deg halo, sundogs, sun pillar
    aurora: float            # 0..1 polar night aurora borealis
    whiteout: float          # 0..1 bright milky daytime whiteout haze
    snow_temp_cold: float    # 0 = wet/mild thaw, 1 = frigid sub-zero squeaky powder
    flake_scale: float       # multiplier for falling crystal size (larger in calm snow)


WEATHER_PRESETS: tuple[WeatherPreset, ...] = (
    WeatherPreset(
        name='Low sun',
        description='Crisp powder, halos and cold glare.',
        sun_elevation_deg=6.5,
        sun_azimuth_rad=-0.38,
        overcast=0.06,
        snowfall=0.0,
        wind_boost=0.08,
        calm_override=0.35,
        ground_drift=0.22,
        rain=0.0,
        ice_fog=0.14,
        halo_strength=1.0,
        aurora=0.0,
        whiteout=0.0,
        snow_temp_cold=1.0,
        flake_scale=0.65,
    ),
    WeatherPreset(
        name='Blue hour',
        description='Cobalt twilight and alpine rose.',
        sun_elevation_deg=-3.6,
        sun_azimuth_rad=-0.22,
        overcast=0.14,
        snowfall=0.08,
        wind_boost=0.05,
        calm_override=0.55,
        ground_drift=0.12,
        rain=0.0,
        ice_fog=0.72,
        halo_strength=0.35,
        aurora=0.12,
        whiteout=0.0,
        snow_temp_cold=0.90,
        flake_scale=0.80,
    ),
    WeatherPreset(
        name='Quiet snow',
        description='Hushed overcast sky and slow flakes.',
        sun_elevation_deg=13.0,
        sun_azimuth_rad=-0.50,
        overcast=0.86,
        snowfall=0.88,
        wind_boost=0.0,
        calm_override=0.92,
        ground_drift=0.05,
        rain=0.0,
        ice_fog=0.28,
        halo_strength=0.0,
        aurora=0.0,
        whiteout=0.18,
        snow_temp_cold=0.55,
        flake_scale=1.35,
    ),
    WeatherPreset(
        name='Whiteout',
        description='Daytime blizzard and driving drift.',
        sun_elevation_deg=11.0,
        sun_azimuth_rad=-0.42,
        overcast=0.98,
        snowfall=1.0,
        wind_boost=1.0,
        calm_override=0.0,
        ground_drift=1.0,
        rain=0.0,
        ice_fog=0.45,
        halo_strength=0.0,
        aurora=0.0,
        whiteout=1.0,
        snow_temp_cold=0.85,
        flake_scale=0.95,
    ),
    WeatherPreset(
        name='Cold rain',
        description='Grey winter thaw on slush and ice.',
        sun_elevation_deg=7.5,
        sun_azimuth_rad=-0.48,
        overcast=0.92,
        snowfall=0.0,
        wind_boost=0.32,
        calm_override=0.0,
        ground_drift=0.0,
        rain=1.0,
        ice_fog=0.32,
        halo_strength=0.0,
        aurora=0.0,
        whiteout=0.0,
        snow_temp_cold=0.0,
        flake_scale=0.75,
    ),
    WeatherPreset(
        name='Polar night',
        description='Moon shadows, stars and aurora.',
        sun_elevation_deg=-18.0,
        sun_azimuth_rad=-0.02,
        overcast=0.05,
        snowfall=0.0,
        wind_boost=0.06,
        calm_override=0.50,
        ground_drift=0.15,
        rain=0.0,
        ice_fog=0.50,
        halo_strength=0.75,
        aurora=1.0,
        whiteout=0.0,
        snow_temp_cold=1.0,
        flake_scale=0.65,
    ),
)

_FIELDS = (
    'sun_elevation_deg',
    'sun_azimuth_rad',
    'overcast',
    'snowfall',
    'wind_boost',
    'calm_override',
    'ground_drift',
    'rain',
    'ice_fog',
    'halo_strength',
    'aurora',
    'whiteout',
    'snow_temp_cold',
    'flake_scale',
)


def _preset_vec(p: WeatherPreset) -> np.ndarray:
    return np.array([getattr(p, k) for k in _FIELDS], dtype=float)


class WinterWeatherCycle:
    """Manual, continuously morphing 6-state winter condition controller."""

    labels = tuple(p.name for p in WEATHER_PRESETS)
    descriptions = tuple(p.description for p in WEATHER_PRESETS)
    duration = 18.0

    def __init__(self, state: int = 0):
        self.index = int(state) % len(WEATHER_PRESETS)
        self.manual = True
        self.progress = 1.0
        self._vec = _preset_vec(WEATHER_PRESETS[self.index])
        self._origin = self._vec.copy()

    def select(self, index: int):
        if index not in range(len(WEATHER_PRESETS)):
            raise ValueError('Unknown weather state')
        if self.index == index:
            return
        self.index = index
        self._origin = self._vec.copy()
        self.progress = 0.0

    def cycle(self):
        self.select((self.index + 1) % len(WEATHER_PRESETS))

    def update(self, dt: float):
        if self.progress < 1.0:
            self.progress = min(1.0, self.progress + max(0.0, dt) / self.duration)
            f = self.progress * self.progress * (3.0 - 2.0 * self.progress)
            target = _preset_vec(WEATHER_PRESETS[self.index])
            self._vec = self._origin * (1.0 - f) + target * f

    def _get(self, name: str) -> float:
        return float(self._vec[_FIELDS.index(name)])

    @property
    def sun_elevation_deg(self) -> float:
        return self._get('sun_elevation_deg')

    @property
    def sun_azimuth_rad(self) -> float:
        return self._get('sun_azimuth_rad')

    @property
    def overcast(self) -> float:
        return self._get('overcast')

    @property
    def snowfall(self) -> float:
        return self._get('snowfall')

    @property
    def storm(self) -> float:
        return self._get('wind_boost')

    @property
    def calm_override(self) -> float:
        return self._get('calm_override')

    @property
    def ground_drift(self) -> float:
        return self._get('ground_drift')

    @property
    def rain(self) -> float:
        return self._get('rain')

    @property
    def ice_fog(self) -> float:
        return self._get('ice_fog')

    @property
    def halo_strength(self) -> float:
        return self._get('halo_strength')

    @property
    def aurora(self) -> float:
        return self._get('aurora')

    @property
    def whiteout(self) -> float:
        return self._get('whiteout')

    @property
    def snow_temp_cold(self) -> float:
        return self._get('snow_temp_cold')

    @property
    def flake_scale(self) -> float:
        return self._get('flake_scale')

    @property
    def sun_vector(self) -> tuple[np.ndarray, float, float]:
        el = math.radians(self.sun_elevation_deg)
        az = self.sun_azimuth_rad
        sun = np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)], dtype='f4')
        daylight = float(smooth(-0.12, 0.045, sun[1]))
        starlight = float(1.0 - smooth(-0.25, -0.065, sun[1])) * (1.0 - self.overcast * 0.92)
        return sun, daylight, starlight

    def sample_wind(self, t: float, base_weather_fn) -> tuple[float, np.ndarray]:
        base_g = float(base_weather_fn(t))
        calm = self.calm_override
        boost = self.storm
        g = base_g * (1.0 - calm * 0.85)
        g = g * (1.0 - boost) + boost * (0.72 + 0.26 * slow_noise(t / 13.0 + 17.0))
        g = max(0.02, min(1.0, g))
        angle = 0.25 + 1.1 * (slow_noise(t / 91.0 + 51.0) - 0.5) + 0.55 * (slow_noise(t / 19.0 + 11.0) - 0.5)
        speed = 0.22 + 8.6 * g * g
        return g, np.array([math.cos(angle) * speed, math.sin(angle) * speed], dtype='f4')
