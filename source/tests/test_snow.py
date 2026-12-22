"""Small invariant checks for the rendering basis, original assets and mix headroom."""
from pathlib import Path
import wave
import numpy as np
from snow import camera_basis, weather, snow_softness

ROOT = Path(__file__).resolve().parent.parent
TEX_DIR = ROOT / 'assets' / 'textures'
AMB_DIR = ROOT / 'assets' / 'audio' / 'ambience'
FOLEY_DIR = ROOT / 'assets' / 'audio' / 'foley'
HORROR_DIR = ROOT / 'assets' / 'audio' / 'horror'


def test_camera_basis_is_orthonormal_without_pole_flip():
    for yaw in np.linspace(-8, 8, 19):
        for pitch in np.linspace(-1.42, 1.42, 11):
            m = camera_basis(yaw, pitch, .002)
            np.testing.assert_allclose(m.T @ m, np.eye(3), atol=2e-7)
            assert np.linalg.det(m) > .99999


def test_weather_is_bounded_continuous_and_has_quiet_intervals():
    t = np.linspace(0, 600, 36001)
    w = np.array([weather(x) for x in t])
    assert w.min() >= .035 and w.max() <= 1.
    assert np.abs(np.diff(w)).max() < .002
    assert np.mean(w < .2) > .1 and np.mean(w > .6) > .05


def test_heightfield_edges_have_no_seam_and_relief_is_small():
    tex = np.load(TEX_DIR / 'snow.npy').astype(float)
    assert tex.shape == (1024, 1024, 4) and np.isfinite(tex).all()
    h = tex[:, :, 0]
    assert h.max() - h.min() < .4
    for axis in (0, 1):
        steps = np.diff(h, axis=axis)
        seam = np.take(h, 0, axis=axis) - np.take(h, -1, axis=axis)
        assert np.sqrt(np.mean(seam ** 2)) < np.sqrt(np.mean(steps ** 2)) * 2


def read_audio(path):
    with wave.open(str(path), 'rb') as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (44100, 2, 2)
        return np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16).reshape(-1, 2) / 32768.


def test_wind_seams_are_no_louder_than_normal_sample_changes():
    for path in [
        AMB_DIR / 'storm_howl.wav',
        AMB_DIR / 'window_wind.wav',
        AMB_DIR / 'rain_hood.wav',
        AMB_DIR / 'aurora_hollow.wav',
        AMB_DIR / 'rain_horror.wav',
        HORROR_DIR / 'redtree_space0.wav',
        HORROR_DIR / 'redtree_space1.wav',
        HORROR_DIR / 'redtree_sub_loop.wav',
        HORROR_DIR / 'lake_red_bed.wav',
    ]:
        a = read_audio(path)
        seam = np.abs(a[-1] - a[0]).max()
        assert seam < np.percentile(np.abs(np.diff(a, axis=0)), 99.9), f'Seam click in {path.name}'


def test_footsteps_are_distinct_faded_and_mix_has_headroom():
    steps = [read_audio(p) for p in sorted(FOLEY_DIR.glob('step*.wav'))]
    assert len(steps) == 24
    assert len(set(a.tobytes() for a in steps)) == 24
    for a in steps:
        assert np.max(np.abs(a[0])) < .001
        assert np.max(np.abs(a[-1])) < .001
        assert np.max(np.abs(a)) < .54
    max_step = .54 * .95 * (.46 + 2.35 * .065) * 2
    max_wind = .34 * ((.075 + 1. * .19) * 1.32 + (.012 + 1. ** 2 * .18) * 1.32 + (.018 + 1. * .045) * 1.12)
    max_breath = .13 * (.08 + 2.35 * .025)
    max_piano = .48 * .22
    assert max_step + max_wind + max_breath + max_piano < 1.


def test_soft_snow_has_less_high_frequency_energy_than_crust():
    def high_fraction(a):
        spectrum = np.abs(np.fft.rfft(a.mean(axis=1))) ** 2
        freq = np.fft.rfftfreq(len(a), 1 / 44100)
        return spectrum[freq > 3000].sum() / spectrum.sum()

    soft = [read_audio(p) for p in sorted(FOLEY_DIR.glob('soft*.wav'))]
    crust = [read_audio(p) for p in sorted(FOLEY_DIR.glob('step*.wav'))]
    assert len(soft) == 18 and max(np.max(np.abs(a)) for a in soft) < .39
    assert np.median([high_fraction(a) for a in soft]) < np.median([high_fraction(a) for a in crust]) * .5


def test_softness_varies_in_walkable_patches():
    values = np.array([snow_softness(0, z) for z in np.linspace(0, 100, 10001)])
    assert values.min() >= 0 and values.max() <= 1
    assert values.max() - values.min() > .7
    assert np.abs(np.diff(values)).max() < .003
