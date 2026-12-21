"""Physically grounded stochastic/granular synthesis for winter foley and ambient audio.

Zero pure sine-wave oscillators for footsteps: uses multi-phase biomechanical
envelopes (heel strike -> sole compression roll -> brittle crystal micro-fracture
impulse trains -> toe-off scuff) plus heavily damped resonant body filtering.
"""
from pathlib import Path
import json
import hashlib
import wave
import numpy as np
from scipy.signal import butter, sosfilt

ROOT = Path(__file__).parent / 'assets'
SR = 44100
rng = np.random.default_rng(902109)
report = {}


def write_wav(name: str, x: np.ndarray, peak: float, mono: bool = False):
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x - x.mean()
        mx = float(np.max(np.abs(x)))
        if mx > 1e-9:
            x = x * (peak / mx)
        out = x if mono else np.column_stack([x, x])
    else:
        x = x - x.mean(axis=0)
        mx = float(np.max(np.abs(x)))
        if mx > 1e-9:
            x = x * (peak / mx)
        out = x.mean(axis=1) if mono else x
    pcm = np.round(np.clip(out, -1.0, 1.0) * 32767).astype('<i2')
    path = ROOT / f'{name}.wav'
    ch = 1 if out.ndim == 1 else out.shape[1]
    with wave.open(str(path), 'wb') as f:
        f.setparams((ch, 2, SR, 0, 'NONE', 'not compressed'))
        f.writeframes(pcm.tobytes())
    report[name] = {
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'seconds': len(out) / SR,
        'channels': ch,
        'peak': float(np.max(np.abs(out))),
        'rms': float(np.sqrt(np.mean(out * out))),
        'loop_delta': float(np.max(np.abs(out[0] - out[-1]))),
    }


def fft_band(n: int, lo: float, hi: float):
    f = np.fft.rfftfreq(n, 1.0 / SR)
    s = np.fft.rfft(rng.normal(size=n))
    mask = np.clip((f - lo) / (lo * 0.28 + 1.0), 0.0, 1.0) * np.clip((hi - f) / (hi * 0.28 + 1.0), 0.0, 1.0)
    x = np.fft.irfft(s * mask, n)
    return x / (np.std(x) + 1e-9)


def bp(x: np.ndarray, lo: float, hi: float, order: int = 2):
    nyq = SR * 0.5
    lo = max(20.0, min(lo, nyq - 200.0))
    hi = max(lo + 40.0, min(hi, nyq - 100.0))
    return sosfilt(butter(order, [lo, hi], btype='bandpass', fs=SR, output='sos'), x)


def lp(x: np.ndarray, cutoff: float, order: int = 2):
    return sosfilt(butter(order, min(cutoff, SR * 0.45), btype='lowpass', fs=SR, output='sos'), x)


def micro_fracture_train(n: int, count: int, t_start_s: float, t_span_s: float, grain_ms_lo: float, grain_ms_hi: float, shape_a: float = 1.6, shape_b: float = 2.8):
    """Stochastic micro-impulse train modeling thousands of brittle ice-crystal fractures / stick-slip events."""
    buf = np.zeros(n, dtype=float)
    s0 = int(t_start_s * SR)
    span = max(64, int(t_span_s * SR))
    starts = s0 + (rng.beta(shape_a, shape_b, size=count) * span).astype(int)
    lengths = rng.integers(max(6, int(grain_ms_lo * 0.001 * SR)), max(12, int(grain_ms_hi * 0.001 * SR)), size=count)
    amps = rng.uniform(0.15, 1.0, size=count) ** 1.3
    for st, ln, amp in zip(starts, lengths, amps):
        if st >= n - 4:
            continue
        end = min(n, st + ln)
        k = end - st
        # Asymmetric sharp fracture attack + rapid viscous damping
        tt = np.arange(k, dtype=float)
        env = np.exp(-tt / max(2.0, k * rng.uniform(0.14, 0.30)))
        buf[st:end] += rng.normal(size=k) * env * amp
    return buf


def build_all():
    # 1. Rebuilt realistic multi-phase crunchy snow footsteps (step00..23)
    for k in range(24):
        dur = rng.uniform(0.42, 0.56)
        n = int(SR * dur)
        t = np.arange(n) / SR
        # Heel-strike compression (0..110ms) + forefoot roll (80..240ms) + toe-off brush (240..360ms)
        heel_env = (1.0 - np.exp(-t / 0.011)) * np.exp(-t / rng.uniform(0.055, 0.085))
        roll_t = np.maximum(0.0, t - rng.uniform(0.065, 0.095))
        roll_env = (1.0 - np.exp(-roll_t / 0.018)) * np.exp(-roll_t / rng.uniform(0.065, 0.095)) * (t > 0.055)
        toe_env = np.exp(-((t - rng.uniform(0.24, 0.30)) / rng.uniform(0.045, 0.065)) ** 2)

        sub_pack = bp(rng.normal(size=n), 55.0, 230.0) * (heel_env * 0.85 + roll_env * 0.45)
        mid_crunch = bp(micro_fracture_train(n, 260, 0.005, 0.21, 0.6, 4.5, 1.4, 2.5), 420.0, 2900.0)
        hi_grit = bp(micro_fracture_train(n, 320, 0.010, 0.23, 0.3, 2.0, 1.5, 2.4), 2200.0, 7200.0)
        scuff = bp(rng.normal(size=n), 950.0, 4400.0) * toe_env * 0.14

        x = 0.72 * sub_pack + 0.52 * mid_crunch * (0.45 + 0.55 * (heel_env + roll_env)) + 0.30 * hi_grit + scuff
        x *= np.minimum(t / 0.006, 1.0) * np.minimum((dur - t) / 0.055, 1.0)
        write_wav(f'step{k:02}', x, rng.uniform(0.40, 0.50))

    # 2. Sub-zero (-18 C) brittle stick-slip squeaky powder (squeak00..15) — ZERO SINE WAVES!
    # Modeled as dense high-frequency comb-tooth micro-fracture clusters (3-6 kHz)
    for k in range(16):
        dur = rng.uniform(0.38, 0.50)
        n = int(SR * dur)
        t = np.arange(n) / SR
        press = (1.0 - np.exp(-t / 0.012)) * np.exp(-t / rng.uniform(0.068, 0.095))
        # Dense stick-slip impulse clusters through 3 tight randomized resonant bands (dry ice friction)
        raw_imp = micro_fracture_train(n, 520, 0.008, 0.19, 0.25, 1.4, 1.6, 2.6)
        f1 = rng.uniform(2300.0, 3100.0)
        f2 = rng.uniform(3500.0, 4650.0)
        f3 = rng.uniform(4900.0, 6400.0)
        slip = (
            bp(raw_imp, f1 * 0.88, f1 * 1.14, order=3) * 0.55
            + bp(raw_imp, f2 * 0.88, f2 * 1.14, order=3) * 0.48
            + bp(raw_imp, f3 * 0.86, f3 * 1.16, order=3) * 0.30
        )
        # Dry granular compression body + crisp powder kick
        body = bp(rng.normal(size=n), 70.0, 290.0) * press * 0.52
        crisp = bp(micro_fracture_train(n, 180, 0.004, 0.16, 0.4, 2.2), 1100.0, 4200.0) * 0.35
        kick = bp(rng.normal(size=n), 1500.0, 5800.0) * np.exp(-((t - rng.uniform(0.19, 0.25)) / 0.038) ** 2) * 0.12
        x = (slip * 0.72 + crisp + body + kick) * np.minimum(t / 0.005, 1.0) * np.minimum((dur - t) / 0.045, 1.0)
        write_wav(f'squeak{k:02}', x, rng.uniform(0.32, 0.40))

    # 3. Solid glacial black ice footsteps (icestep00..15) — ZERO SINE WAVES!
    # Dry rubber boot heel slap + brittle surface frost grit + occasional tiny ice-plate micro-tick
    for k in range(16):
        dur = rng.uniform(0.30, 0.42)
        n = int(SR * dur)
        t = np.arange(n) / SR
        # Heel contact: tight 12ms rubber slap + heavily damped dense ice-sheet thump
        heel_hit = rng.normal(size=n) * np.exp(-t / rng.uniform(0.007, 0.013))
        rubber = bp(heel_hit, 160.0, 1450.0) * 0.68
        plate_thud = bp(rng.normal(size=n) * np.exp(-t / 0.024), 58.0, 165.0) * 0.55
        # Forefoot secondary plant (~65-95ms later)
        t2 = np.maximum(0.0, t - rng.uniform(0.062, 0.092))
        fore_hit = rng.normal(size=n) * np.exp(-t2 / 0.010) * (t > 0.058)
        fore = bp(fore_hit, 190.0, 1800.0) * 0.36
        # Frost crystals & thin ice-grit scraping under rubber boot tread
        grit = bp(micro_fracture_train(n, 95, 0.003, 0.14, 0.25, 1.3, 1.3, 2.8), 2200.0, 9200.0) * 0.44
        # Occasional tiny brittle micro-crack tick under load (1 in 3 steps)
        tick = np.zeros(n)
        if k % 3 == 0:
            tk = int(rng.uniform(0.015, 0.085) * SR)
            tl = int(0.012 * SR)
            if tk + tl < n:
                tt = np.arange(tl) / SR
                tick[tk:tk + tl] = bp(rng.normal(size=tl) * np.exp(-tt / 0.0025), 1600.0, 6200.0) * 0.32
        x = (rubber + plate_thud + fore + grit + tick) * np.minimum(t / 0.002, 1.0) * np.minimum((dur - t) / 0.04, 1.0)
        write_wav(f'icestep{k:02}', x, rng.uniform(0.32, 0.40))

    # 4. Hollow timber porch plank footsteps (woodstep00..15) — ZERO SINE WAVES!
    # Broadband impact filtered through damped wooden-plank body bands + dry snow grit scuff
    for k in range(16):
        dur = rng.uniform(0.32, 0.44)
        n = int(SR * dur)
        t = np.arange(n) / SR
        imp1 = rng.normal(size=n) * np.exp(-t / rng.uniform(0.008, 0.015))
        t2 = np.maximum(0.0, t - rng.uniform(0.065, 0.095))
        imp2 = rng.normal(size=n) * np.exp(-t2 / 0.011) * (t > 0.060)
        exc = imp1 + imp2 * 0.50
        f0 = rng.uniform(95.0, 145.0)
        plank = (
            bp(exc, f0 * 0.80, f0 * 1.25, order=2) * 0.85
            + bp(exc, f0 * 1.9, f0 * 2.8, order=2) * 0.42
            + bp(exc, 420.0, 1350.0, order=2) * 0.24
        )
        scuff = bp(micro_fracture_train(n, 45, 0.005, 0.14, 0.3, 1.6), 1400.0, 5200.0) * 0.22
        x = (plank + scuff) * np.minimum(t / 0.0025, 1.0) * np.minimum((dur - t) / 0.045, 1.0)
        write_wav(f'woodstep{k:02}', x, rng.uniform(0.34, 0.42))

    # 5. Frozen lake dispersive ice singing & thermal stress groans (ice_sing0..3) — mono for 3D HRTF!
    for k in range(4):
        dur = 4.4 + k * 0.65
        n = int(SR * dur)
        t = np.arange(n) / SR
        t_rel = np.maximum(0.0, t - 0.10)
        # Authentic dispersive ice flexural wave: steep downward chirp + broadband ice crack onset
        chirp_f = 88.0 + (740.0 + k * 145.0) * np.exp(-t_rel / (0.18 + k * 0.035))
        ph = 2.0 * np.pi * np.cumsum(chirp_f) / SR
        sing = (np.sin(ph) * 0.52 + np.sin(ph * 1.49 + 0.5) * 0.22) * (1.0 - np.exp(-t_rel / 0.010)) * np.exp(-t_rel / (0.82 + k * 0.18))
        groan = bp(rng.normal(size=n), 32.0, 95.0) * np.exp(-((t - 0.65) / 0.85) ** 2) * 0.65
        crack = bp(micro_fracture_train(n, 28, 0.08, 0.14, 0.4, 3.0), 650.0, 4800.0) * 0.55
        mono = np.tanh((sing + groan + crack) * 1.15) * np.minimum(t / 0.012, 1.0) * np.minimum((dur - t) / 0.35, 1.0)
        write_wav(f'ice_sing{k}', mono, 0.26, mono=True)

    # 6. Rare spatial winter forest cues (mono for true 3D HRTF placement at nearby trees!)
    # 6a. Sub-zero pine trunk stress creaks (creak0..3) — slow wood-fiber stick-slip pops
    for k in range(4):
        dur = rng.uniform(1.4, 2.2)
        n = int(SR * dur)
        t = np.arange(n) / SR
        # Irregular spaced micro-slips accelerating slightly then halting
        slips = np.zeros(n)
        pos_s = 0.08
        rate_s = rng.uniform(0.028, 0.052)
        while pos_s < dur - 0.25:
            st = int(pos_s * SR)
            ln = int(rng.uniform(0.003, 0.009) * SR)
            if st + ln < n:
                tt = np.arange(ln) / SR
                slips[st:st + ln] += rng.normal(size=ln) * np.exp(-tt / 0.0022) * rng.uniform(0.4, 1.0)
            pos_s += rate_s * rng.uniform(0.65, 1.45)
            rate_s *= rng.uniform(0.96, 1.06)
        f_trunk = rng.uniform(190.0, 340.0)
        creak = (
            bp(slips, f_trunk * 0.8, f_trunk * 1.35, order=2) * 0.75
            + bp(slips, f_trunk * 2.1, f_trunk * 3.2, order=2) * 0.45
            + bp(slips, 900.0, 2800.0, order=2) * 0.22
        )
        env = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 0.7
        write_wav(f'creak{k}', creak * env, 0.24, mono=True)

    # 6b. Snow sloughing / sliding off a heavy spruce bough (slough0..3)
    for k in range(4):
        dur = rng.uniform(1.6, 2.3)
        n = int(SR * dur)
        t = np.arange(n) / SR
        # Branch rustle (0.05..0.65s) -> falling powder cascade (0.35..0.95s) -> soft snowpack whump (0.85..1.35s)
        rustle = bp(rng.normal(size=n), 1100.0, 5200.0) * np.exp(-((t - 0.35) / 0.24) ** 2) * 0.42
        cascade = bp(micro_fracture_train(n, 160, 0.25, 0.65, 1.0, 6.0), 600.0, 3800.0) * 0.38
        whump_t = rng.uniform(0.82, 1.08)
        whump = lp(rng.normal(size=n), 280.0) * np.exp(-((t - whump_t) / 0.14) ** 2) * 0.78
        poof = bp(rng.normal(size=n), 320.0, 2100.0) * np.exp(-((t - (whump_t + 0.06)) / 0.18) ** 2) * 0.32
        x = (rustle + cascade + whump + poof) * np.minimum(t / 0.04, 1.0) * np.minimum((dur - t) / 0.25, 1.0)
        write_wav(f'slough{k}', x, 0.26, mono=True)

    # 7. Seamless mono directional wind & gust stems (OpenAL Soft HRTF requires MONO buffers for true 3D!)
    for name, dur_s, lo, hi, pk in (
        ('air_mono', 23, 65.0, 1200.0, 0.34),
        ('powder_mono', 29, 750.0, 5400.0, 0.34),
        ('gust_sweep', 19, 110.0, 2400.0, 0.34),
        ('pines_mono', 26, 220.0, 2600.0, 0.26),
        ('hearth_mono', 18, 55.0, 280.0, 0.20),
    ):
        n = dur_s * SR
        t = np.arange(n) / SR
        if name == 'hearth_mono':
            warm = fft_band(n, 55.0, 280.0) * 0.34
            crackle = np.zeros(n)
            for _ in range(110):
                pos = int(rng.integers(n))
                ln = int(rng.uniform(0.003, 0.014) * SR)
                tt = np.arange(ln) / SR
                crackle[(pos + np.arange(ln)) % n] += rng.normal(size=ln) * np.exp(-tt / rng.uniform(0.001, 0.004)) * rng.uniform(0.14, 0.50)
            sig = warm + bp(crackle, 900.0, 6200.0) * 0.42
        else:
            sig = fft_band(n, lo, hi)
            if name == 'pines_mono':
                sig = sig * 0.70 + fft_band(n, 90.0, 480.0) * 0.30
                sig *= 0.74 + 0.26 * np.sin(2.0 * np.pi * t / dur_s)
            elif name == 'gust_sweep':
                sig = sig * 0.65 + fft_band(n, 600.0, 4200.0) * 0.35
                sig *= 0.60 + 0.40 * np.sin(2.0 * np.pi * t / dur_s)
        write_wav(name, sig, pk, mono=True)

    # Keep stereo pines.wav & hearth.wav for pygame fallback too
    n_p = 26 * SR
    tp = np.arange(n_p) / SR
    pl = (fft_band(n_p, 240.0, 2400.0) * 0.65 + fft_band(n_p, 90.0, 520.0) * 0.35) * (0.72 + 0.28 * np.sin(2.0 * np.pi * tp / 26))
    pr = (fft_band(n_p, 240.0, 2400.0) * 0.65 + fft_band(n_p, 90.0, 520.0) * 0.35) * (0.72 + 0.28 * np.cos(2.0 * np.pi * tp / 26))
    write_wav('pines', np.column_stack([pl, pr]), 0.24)

    n_h = 18 * SR
    warm = fft_band(n_h, 55.0, 280.0) * 0.32
    crackle = np.zeros(n_h)
    for _ in range(110):
        pos = int(rng.integers(n_h))
        ln = int(rng.uniform(0.003, 0.014) * SR)
        tt = np.arange(ln) / SR
        crackle[(pos + np.arange(ln)) % n_h] += rng.normal(size=ln) * np.exp(-tt / rng.uniform(0.001, 0.004)) * rng.uniform(0.12, 0.48)
    hmono = warm + bp(crackle, 900.0, 6200.0) * 0.40
    write_wav('hearth', np.column_stack([hmono, np.roll(hmono, 311)]), 0.18)

    (ROOT / 'winter-audio-provenance.json').write_text(json.dumps({
        'seed': 902109,
        'generator': 'build_winter_audio.py',
        'sample_rate': SR,
        'method': 'Granular fracture-impulse synthesis (zero sine-wave footsteps), damped resonant wood/ice bodies, forest creaks/sloughs, and mono HRTF directional stems.',
        'assets': report,
    }, indent=2))
    print('Generated', len(report), 'granular winter foley & 3D HRTF audio assets.')


if __name__ == '__main__':
    build_all()
