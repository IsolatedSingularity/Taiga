"""Auto-slice and normalize user-downloaded CC0 real field recordings into Snow assets.

Drop real CC0 WAV/OGG recordings into:
  source/raw_audio/snow/    -> slices up to 24 clean snow steps   (step00..23.wav)
  source/raw_audio/squeak/  -> slices up to 16 cold snow squeaks  (squeak00..15.wav)
  source/raw_audio/ice/     -> slices up to 16 frozen lake steps  (icestep00..15.wav)
  source/raw_audio/wood/    -> slices up to 16 timber deck steps  (woodstep00..15.wav)

Then run:
  python source/import_foley.py
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import wave
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / 'raw_audio'
ASSETS = ROOT / 'assets' / 'audio' / 'foley'
SR = 44100

CATEGORIES = {
    'snow': ('step', 24, 0.46),
    'squeak': ('squeak', 16, 0.38),
    'ice': ('icestep', 16, 0.38),
    'wood': ('woodstep', 16, 0.40),
}


def load_audio_mono_44k(path: Path) -> np.ndarray:
    """Load WAV (16/24/32-bit PCM or 32-bit IEEE float) or OGG and resample to 44.1 kHz."""
    if path.suffix.lower() == '.wav':
        try:
            from scipy.io import wavfile
            sr, data = wavfile.read(str(path))
            a = data.astype('f8')
            if np.issubdtype(data.dtype, np.integer):
                a = (a - 128.0) / 128.0 if data.dtype == np.uint8 else a / float(np.iinfo(data.dtype).max)
            if a.ndim > 1:
                a = a[:, :min(2, a.shape[1])].mean(axis=1)
        except Exception:
            with wave.open(str(path), 'rb') as wf:
                ch = wf.getnchannels()
                sw = wf.getsampwidth()
                sr = wf.getframerate()
                raw = wf.readframes(wf.getnframes())
            if sw == 2:
                a = np.frombuffer(raw, dtype='<i2').astype('f8') / 32768.0
            elif sw == 3:
                b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
                v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
                v = np.where(v >= 0x800000, v - 0x1000000, v)
                a = v.astype('f8') / 8388608.0
            elif sw == 4:
                a = np.frombuffer(raw, dtype='<i4').astype('f8') / 2147483648.0
            else:
                raise ValueError(f'Unsupported WAV sample width {sw} in {path}')
            if ch > 1:
                a = a.reshape(-1, ch).mean(axis=1)
    else:
        import pygame
        if pygame.mixer.get_init() is None:
            pygame.mixer.init(SR, -16, 2, 1024)
        snd = pygame.mixer.Sound(str(path))
        arr = pygame.sndarray.array(snd).astype('f8') / 32768.0
        a = arr.mean(axis=1) if arr.ndim > 1 else arr
        sr = SR

    a -= a.mean()
    if sr != SR:
        new_n = int(round(len(a) * SR / sr))
        x_old = np.linspace(0.0, 1.0, len(a), endpoint=False)
        x_new = np.linspace(0.0, 1.0, new_n, endpoint=False)
        a = np.interp(x_new, x_old, a)
    return a


def slice_footsteps(signal: np.ndarray, max_slices: int = 24, min_gap_s: float = 0.28, max_len_s: float = 0.56) -> list[np.ndarray]:
    """Detect clean individual footstep transients via adaptive RMS envelope thresholding."""
    if len(signal) < int(0.08 * SR):
        return []
    win = int(0.015 * SR)
    hop = int(0.004 * SR)
    sq = signal * signal
    csum = np.concatenate([[0.0], np.cumsum(sq)])
    rms = np.sqrt(np.maximum(0.0, (csum[win::hop] - csum[:-win:hop]) / win))
    if len(rms) < 4:
        return [signal]

    # Single short clip (< 0.85 s): treat as one already-isolated footstep
    if len(signal) <= int(0.85 * SR):
        peak = float(np.max(np.abs(signal)))
        if peak < 1e-4:
            return []
        nz = np.flatnonzero(np.abs(signal) > peak * 0.03)
        if len(nz) == 0:
            return []
        s0 = max(0, int(nz[0]) - int(0.008 * SR))
        s1 = min(len(signal), int(nz[-1]) + int(0.035 * SR))
        return [signal[s0:s1]]

    noise_floor = float(np.percentile(rms, 25))
    peak_rms = float(np.percentile(rms, 99.5))
    if peak_rms <= noise_floor * 1.8:
        return []
    hi_th = noise_floor + (peak_rms - noise_floor) * 0.22
    lo_th = noise_floor + (peak_rms - noise_floor) * 0.06

    slices = []
    i = 0
    min_gap_frames = int(min_gap_s * SR / hop)
    max_frames = int(max_len_s * SR / hop)
    while i < len(rms) and len(slices) < max_slices * 2:
        if rms[i] >= hi_th:
            # Backtrack slightly to true onset
            start_f = max(0, i - 3)
            end_f = min(len(rms) - 1, start_f + max_frames)
            j = i + 4
            while j < end_f and rms[j] > lo_th:
                j += 1
            end_f = min(len(rms) - 1, j + 8)
            s0 = max(0, start_f * hop - int(0.006 * SR))
            s1 = min(len(signal), end_f * hop + win)
            clip = signal[s0:s1].copy()
            if len(clip) >= int(0.09 * SR):
                slices.append(clip)
            i = max(end_f, start_f + min_gap_frames)
        else:
            i += 1
    # Prefer the cleanest, highest-SNR slices if more than max_slices were found
    slices.sort(key=lambda c: float(np.sqrt(np.mean(c * c))), reverse=True)
    return slices[:max_slices]


def save_clean_step(path: Path, clip: np.ndarray, target_peak: float):
    clip = clip.astype('f8') - float(np.mean(clip))
    mx = float(np.max(np.abs(clip)))
    if mx > 1e-9:
        clip *= target_peak / mx
    fade_in = min(int(0.004 * SR), len(clip) // 4)
    fade_out = min(int(0.038 * SR), len(clip) // 2)
    if fade_in > 1:
        clip[:fade_in] *= np.linspace(0.0, 1.0, fade_in)
    if fade_out > 1:
        clip[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)
    stereo = np.column_stack([clip, clip])
    pcm = np.round(np.clip(stereo, -1.0, 1.0) * 32767).astype('<i2')
    with wave.open(str(path), 'wb') as wf:
        wf.setparams((2, 2, SR, 0, 'NONE', 'not compressed'))
        wf.writeframes(pcm.tobytes())


def import_all(raw_dir: Path = RAW, assets_dir: Path = ASSETS) -> dict:
    summary = {}
    for cat, (prefix, target_count, peak) in CATEGORIES.items():
        folder = raw_dir / cat
        if not folder.is_dir():
            continue
        files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in ('.wav', '.ogg'))
        if not files:
            continue
        clips = []
        sources = []
        for f in files:
            sig = load_audio_mono_44k(f)
            found = slice_footsteps(sig, max_slices=target_count)
            clips.extend(found)
            sources.append({'file': f.name, 'slices': len(found)})
        if not clips:
            continue
        # Populate all target_count slots by cycling with subtle natural pitch/gain variation if needed
        rng = np.random.default_rng(7711)
        for idx in range(target_count):
            base = clips[idx % len(clips)].copy()
            if idx >= len(clips):
                # Subtle +/- 4% speed/timbre variation so no two recycled steps sound identical
                rate = float(rng.uniform(0.955, 1.045))
                nx = int(round(len(base) / rate))
                base = np.interp(np.linspace(0, 1, nx, endpoint=False), np.linspace(0, 1, len(base), endpoint=False), base)
            jitter_peak = peak * float(rng.uniform(0.88, 1.04))
            save_clean_step(assets_dir / f'{prefix}{idx:02}.wav', base, jitter_peak)
        summary[cat] = {'prefix': prefix, 'written': target_count, 'unique_slices': len(clips), 'sources': sources}
    if summary:
        (assets_dir / 'imported-foley-provenance.json').write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == '__main__':
    res = import_all()
    if not res:
        print('No footstep folders found in source/raw_audio/{snow,squeak,ice,wood}.')
    else:
        print(json.dumps(res, indent=2))
