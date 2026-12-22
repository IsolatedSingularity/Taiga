"""Unified, full-bandwidth audio processor for Taiga.

Processes user-supplied raw recordings in source/raw_audio/ into runtime assets
under source/assets/audio/ following Taiga's Heavy Bass & Real-Field-Recording design:
  1. Breath (raw_audio/breath/492147...):
     Raw, UNMASKED human inhales & exhales + WSOLA 1.55x fast-breath variants.
  2. Creature Mumbling (raw_audio/creatures/514495...):
     6 forward 3D mono phrases + 6 true time-reversed backward phrases.
  3. Cold Rain + Dark Forest Horror Ambience (raw_audio/rain/609035...):
     FULL 154.3s duration, exact ITU-R BS.775-3 linear 5.1 -> stereo downmix.
  4. Real Field-Recorded Rain Beds & 3D Water Droplets (raw_audio/rain/413854, 114521, 810692):
     - ambience/rain.wav (413854 freezing rain on snow-covered leaves, HPF cleaned)
     - ambience/rain_roof.wav (810692 heavy rain on wood roof/dock)
     - ambience/rain_hood.wav (114521 intimate close rain-on-hood stereo texture)
     - foley/droplet00..11.wav (12 REAL field-recorded droplet impacts, zero synthetic hang-drum!)
  5. Real Winter Storm Howl & Window Draft Winds (raw_audio/wind/505999, 69512):
     - ambience/storm_howl.wav (505999 deep sub-heavy howling winter storm stereo loop)
     - ambience/window_wind.wav (69512 haunting cabin window/ridge whistling wind stereo loop)
  6. Real Crunchy Snow Footsteps for Stalkers & Deep Snow (raw_audio/footsteps/883836):
     - foley/roamer_step00..11.wav (12 mono 3D HRTF stalker snow footsteps)
     - foley/dense00..15.wav (16 grounded warm packed-snow footsteps)
  7. Cinema Heavy Sub-Bass / 808 Horror Cues (Zimmer / Little Nightmares philosophy):
     - horror/run_boom.wav (42-52 Hz Run card sub-drop)
     - horror/stalker_sub0..2.wav (3 intricate 808 / bowed-sub dread drops for stalker eye-contact, vocal-carved)
     - horror/redtree_sub_loop.wav (seamless brooding sub-bass pulse for Red Tree stare & Dark Mode)
  8. New Creature & Frozen Lake Horror Recordings (raw_audio/creatures/134930, 134931, 134932, 140889, 46284):
     - horror/lake_red_bed.wav (134930 eerie sub-heavy drone for Frozen Lake Red Mode)
     - horror/redmode_growl.wav (134931 monster growl on probabilistic non-Run Red Mode trigger)
     - horror/monster_breath0..5.wav (134932 6 3D mono raspy creature breathing cycles)
     - horror/scissor_shear0..4.wav (140889 AIFF 5 crisp 3D mono metallic scissor shear snaps)
     - horror/teeth_chatter0..4.wav (46284 5 unsettling 3D mono skeletal teeth-chatter bursts)
  9. Holistic Biome Acoustic Foley (organic physical synthesis):
     - ambience/hearth_fire.wav (Timber Outpost 3D crackling hearth fire loop)
     - foley/cabin_creak0..3.wav (Timber Outpost sub-zero timber log settling creaks)
     - foley/frost_crack0..5.wav (Boreal Taiga sub-zero pine sap frost-cracks)
     - foley/ice_sing0..3.wav (Frozen Lake dispersive black-ice singing chirps)
     - horror/ice_boom0..2.wav (Frozen Lake subterranean 36-72 Hz thermal ice-quake booms)
 10. Voice Lines (raw_audio/voices/):
     - horror/run_voice.wav + 10 Sarah protagonist dialogue clips (5 classic + 5 new Fish Audio).
"""
from __future__ import annotations
from math import gcd
import os
from pathlib import Path
import sys
import wave
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt, resample_poly

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / 'raw_audio'
VOICES_RAW = RAW / 'voices'
AUDIO = ROOT / 'assets' / 'audio'
SR = 44100


def load_wav_float(path: Path) -> tuple[int, np.ndarray]:
    """Load 16/24/32-bit PCM or float WAV into float64 shape (N, C) in [-1, 1]."""
    try:
        sr, data = wavfile.read(str(path))
        x = data.astype(np.float64)
        if np.issubdtype(data.dtype, np.integer):
            if data.dtype == np.uint8:
                x = (x - 128.0) / 128.0
            else:
                x /= float(np.iinfo(data.dtype).max)
        if x.ndim == 1:
            x = x[:, None]
        return int(sr), x
    except Exception:
        with wave.open(str(path), 'rb') as wf:
            ch, sr, sw, nf = wf.getnchannels(), wf.getframerate(), wf.getsampwidth(), wf.getnframes()
            raw = wf.readframes(nf)
        if sw == 3:
            b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
            v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int8).astype(np.int32) << 16))
            x = v.astype(np.float64).reshape(-1, ch) / 8388608.0
        elif sw == 2:
            x = np.frombuffer(raw, dtype='<i2').astype(np.float64).reshape(-1, ch) / 32768.0
        else:
            raise ValueError(f'Unsupported WAV sample width {sw}: {path}')
        return int(sr), x


def to_44k(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR:
        return x
    g = gcd(sr, SR)
    return resample_poly(x, SR // g, sr // g, axis=0)


def write_wav_16(path: Path, x: np.ndarray, sr: int = SR):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        ch = 1
        pcm = np.round(np.clip(arr, -0.995, 0.995) * 32767.0).astype('<i2')
    else:
        ch = arr.shape[1]
        pcm = np.round(np.clip(arr, -0.995, 0.995) * 32767.0).astype('<i2')
    with wave.open(str(path), 'wb') as wf:
        wf.setnchannels(ch)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def hpf(x: np.ndarray, hz: float, order: int = 2) -> np.ndarray:
    sos = butter(order, hz, btype='highpass', fs=SR, output='sos')
    return sosfiltfilt(sos, x, axis=0)


def lpf(x: np.ndarray, hz: float, order: int = 2) -> np.ndarray:
    sos = butter(order, min(hz, SR * 0.45), btype='lowpass', fs=SR, output='sos')
    return sosfiltfilt(sos, x, axis=0)


def seamless_loop_wrap(x: np.ndarray, xf_s: float = 1.8) -> np.ndarray:
    """Create a click-free equal-power crossfaded loop while keeping internal audio untouched."""
    xf = min(int(xf_s * SR), len(x) // 4)
    n_body = len(x) - xf
    body = x[:n_body].copy()
    tail = x[n_body:].copy()
    t = np.linspace(0.0, 1.0, xf)
    w_in = np.sin(t * np.pi * 0.5)
    w_out = np.cos(t * np.pi * 0.5)
    if body.ndim == 2:
        body[:xf] = body[:xf] * w_in[:, None] + tail * w_out[:, None]
        body -= np.mean(body, axis=0, keepdims=True)
    else:
        body[:xf] = body[:xf] * w_in + tail * w_out
        body -= np.mean(body)
    return body


def _pick_best_rms_window(x: np.ndarray, dur_s: float, quantile: float = 0.85) -> np.ndarray:
    """Pick a sustained rich energy window (avoiding quiet starts/ends) of length dur_s."""
    n = int(dur_s * SR)
    if len(x) <= n:
        return x.copy()
    step = SR * 2
    scores = []
    for s0 in range(0, len(x) - n + 1, step):
        seg = x[s0:s0 + n]
        scores.append((float(np.sqrt(np.mean(seg ** 2))), s0))
    scores.sort(key=lambda it: it[0])
    idx = min(len(scores) - 1, max(0, int(len(scores) * quantile)))
    s0 = scores[idx][1]
    return x[s0:s0 + n].copy()


def _extract_isolated_transients(
    mono: np.ndarray,
    count: int,
    pre_s: float = 0.012,
    post_s: float = 0.165,
    min_gap_s: float = 0.24,
    hp_det_hz: float = 700.0,
) -> list[np.ndarray]:
    """Locate the cleanest, highest-SNR real transient hits in a recording and slice tight one-shots."""
    det = np.abs(hpf(mono, hp_det_hz, order=2))
    # Fast RMS (4 ms) vs slow background RMS (90 ms) to score crisp isolated drop impacts
    win_f = max(8, int(0.004 * SR))
    win_s = max(64, int(0.090 * SR))
    sq = det * det
    c = np.concatenate([[0.0], np.cumsum(sq)])
    fast = np.sqrt(np.maximum(0.0, (c[win_f:] - c[:-win_f]) / win_f))
    slow = np.sqrt(np.maximum(1e-12, (c[win_s:] - c[:-win_s]) / win_s))
    L = min(len(fast), len(slow))
    snr = fast[:L] / (slow[:L] + 1e-5)

    pre = int(pre_s * SR)
    post = int(post_s * SR)
    gap = int(min_gap_s * SR)
    # Candidate peaks spaced cleanly away from file edges
    order = np.argsort(snr)[::-1]
    chosen: list[int] = []
    for idx in order:
        i = int(idx)
        if i < pre + 400 or i + post >= len(mono) - 400:
            continue
        if any(abs(i - p) < gap for p in chosen):
            continue
        chosen.append(i)
        if len(chosen) >= count:
            break
    chosen.sort()

    clips: list[np.ndarray] = []
    for idx in chosen:
        seg = mono[idx - pre:idx + post].copy()
        seg -= np.mean(seg)
        # Smooth attack + natural exponential/cosine decay so real background rain never cuts abruptly
        n = len(seg)
        t = np.arange(n, dtype=np.float64) / SR
        att = np.clip(t / max(pre_s * 0.72, 0.004), 0.0, 1.0)
        att = 0.5 - 0.5 * np.cos(np.pi * att)
        tail_t = np.maximum(0.0, t - pre_s * 1.15)
        # Gentle organic decay into zero (preserves real drop splash & short tail, cleanly fades ambient bed)
        dec = np.exp(-tail_t / max(post_s * 0.34, 0.032)) * (1.0 - np.clip((t - (n / SR - 0.035)) / 0.035, 0.0, 1.0) ** 2)
        seg *= att * dec
        seg[0] = 0.0
        seg[-1] = 0.0
        clips.append(seg)
    return clips


def fade_edges(x: np.ndarray, fin_s: float = 0.03, fout_s: float = 0.08) -> np.ndarray:
    y = x.copy()
    n = len(y)
    fi = min(int(fin_s * SR), n // 3)
    fo = min(int(fout_s * SR), n // 2)
    if fi > 1:
        w = np.sin(np.linspace(0.0, np.pi * 0.5, fi)) ** 1.2
        y[:fi] *= w[:, None] if y.ndim == 2 else w
    if fo > 1:
        w = np.cos(np.linspace(0.0, np.pi * 0.5, fo)) ** 1.3
        y[-fo:] *= w[:, None] if y.ndim == 2 else w
    y[0] = 0.0
    y[-1] = 0.0
    return y


def norm_peak(x: np.ndarray, target: float) -> np.ndarray:
    y = x - np.mean(x, axis=0, keepdims=True)
    pk = float(np.max(np.abs(y))) + 1e-12
    return y * (target / pk)


def wsola_time_stretch(stereo: np.ndarray, speed: float = 1.55, win_ms: float = 32.0, search_ms: float = 10.0) -> np.ndarray:
    """Stereo-coherent WSOLA time-scale modification (speeds up audio while preserving 1.0x pitch/formants!)."""
    x = np.asarray(stereo, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    n_in, ch = x.shape
    L = int(round(win_ms * 1e-3 * SR))
    if L % 2 == 1:
        L += 1
    Hs = L // 2
    Ha = max(1, int(round(Hs * speed)))
    delta = int(round(search_ms * 1e-3 * SR))
    win = np.hanning(L)
    mono = x.mean(axis=1)

    n_frames = max(2, int((n_in - L) // Ha) + 1)
    out_len = (n_frames - 1) * Hs + L
    out = np.zeros((out_len, ch), dtype=np.float64)
    norm = np.zeros(out_len, dtype=np.float64)

    # First frame starts cleanly at 0
    out[:L] += x[:L] * win[:, None]
    norm[:L] += win
    prev_pos = 0

    for fi in range(1, n_frames):
        # Natural continuation segment from previous chosen grain
        nat = prev_pos + Hs
        nom = int(round(fi * Ha))
        lo = max(0, nom - delta)
        hi = min(n_in - L, nom + delta)
        if hi < lo:
            best = max(0, min(n_in - L, nom))
        else:
            ref_end = min(n_in, nat + Hs)
            ref = mono[nat:ref_end]
            rlen = len(ref)
            if rlen < 16:
                best = max(0, min(n_in - L, nom))
            else:
                ref_n = ref - np.mean(ref)
                ref_e = float(np.dot(ref_n, ref_n)) + 1e-12
                best = nom
                best_score = -1e9
                for cand in range(lo, hi + 1, 2):
                    seg = mono[cand:cand + rlen]
                    seg_n = seg - np.mean(seg)
                    denom = np.sqrt(ref_e * (float(np.dot(seg_n, seg_n)) + 1e-12))
                    score = float(np.dot(ref_n, seg_n)) / denom
                    if score > best_score:
                        best_score = score
                        best = cand
        y0 = fi * Hs
        out[y0:y0 + L] += x[best:best + L] * win[:, None]
        norm[y0:y0 + L] += win
        prev_pos = best

    out /= np.maximum(norm[:, None], 1e-6)
    return out


def process_breathing():
    """Slice 3 natural UNMASKED inhales & exhales + 3 WSOLA pitch-preserved fast-breath pairs from 492147."""
    src_files = sorted((RAW / 'breath').glob('*.wav'))
    if not src_files:
        print('SKIP breathing: no WAV in raw_audio/breath/')
        return
    sr, raw = load_wav_float(src_files[0])
    x = to_44k(raw, sr)
    # Keep raw natural human outdoor breath texture (ZERO spectral subtraction -> NO "through a mask" sound!)
    # Clean in-phase mid cancels out-of-phase outdoor mic wind buffeting while retaining 100% open air & mouth timbre!
    mid = 0.5 * (x[:, 0] + x[:, 1]) if x.shape[1] >= 2 else x[:, 0]
    side = 0.5 * (x[:, 0] - x[:, 1]) if x.shape[1] >= 2 else np.zeros_like(mid)

    # Ultra-gentle 65 Hz rumble cut ONLY (preserves warm chest/mouth body and natural airy presence)
    mid_hp = hpf(mid, 65.0, order=2)
    side_hp = hpf(side, 140.0, order=2)

    # Exact verified human breath spans (avoiding the 13.0s mic bump completely!)
    inhale_spans = ((0.42, 1.38), (4.76, 5.78), (9.60, 10.72))
    exhale_spans = ((1.88, 3.04), (6.70, 7.82), (11.34, 12.78))

    out_dir = AUDIO / 'foley'
    for kind, spans, pk_target, fin_s, fout_s in (
        ('in', inhale_spans, 0.25, 0.055, 0.10),
        ('out', exhale_spans, 0.33, 0.045, 0.14),
    ):
        for k, (a, b) in enumerate(spans):
            s0, s1 = int(a * SR), int(b * SR)
            mc = mid_hp[s0:s1].copy()
            sc = side_hp[s0:s1].copy() * 0.40
            raw_seg = np.column_stack([mc + sc, mc - sc])

            st = norm_peak(fade_edges(raw_seg, fin_s=fin_s, fout_s=fout_s), pk_target)
            write_wav_16(out_dir / f'breath_{kind}{k}.wav', st)
            rms = float(np.sqrt(np.mean(st ** 2)))
            print(f'  breath_{kind}{k}.wav      [{a:5.2f}-{b:5.2f}s] dur={len(st)/SR:.2f}s rms={rms:.4f} pk={np.max(np.abs(st)):.3f}')

            # Pitch-preserving WSOLA 1.55x faster panicked breath (ZERO chipmunk pitch shift!)
            fast_seg = wsola_time_stretch(raw_seg, speed=1.55, win_ms=30.0, search_ms=9.0)
            fast_st = norm_peak(fade_edges(fast_seg, fin_s=0.032, fout_s=0.075), pk_target * 1.12)
            write_wav_16(out_dir / f'breath_fast_{kind}{k}.wav', fast_st)
            f_rms = float(np.sqrt(np.mean(fast_st ** 2)))
            print(f'  breath_fast_{kind}{k}.wav [{a:5.2f}-{b:5.2f}s] dur={len(fast_st)/SR:.2f}s rms={f_rms:.4f} pk={np.max(np.abs(fast_st)):.3f}')


def build_run_boom():
    """Synthesize a visceral, headphone-safe REALLY DEEP 42-52 Hz sub-bass drop for the night Run card.

    Mastering chain:
      - Mono centered sub fundamental (118 Hz chest punch -> heavy 46->38 Hz sub sustain)
      - Warm 2nd/3rd tube harmonics (80-150 Hz) so weight translates cleanly on any headphones
      - Subtle decorrelated cavernous dark air bloom above 170 Hz (strictly mono below 150 Hz!)
      - Brickwall-clean 4th-order Butterworth 28 Hz HPF so headphone drivers never bottom out
      - Controlled -2.2 dBFS peak (0.78) with smooth soft-knee saturation and zero clipping
    """
    dur = 4.2
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR

    # Pitch trajectory: 30 ms chest impact (120->54 Hz) diving straight into visceral 46->43 Hz headphone sub sweet spot
    freq = 43.0 + 11.0 * np.exp(-t / 0.55) + 66.0 * np.exp(-t / 0.032)
    phase = 2.0 * np.pi * np.cumsum(freq) / SR

    # Smooth click-free 14 ms attack, massive sustained sub pressure across 0.02..1.7s, velvety dark decay
    att = np.clip(t / 0.014, 0.0, 1.0)
    att = 0.5 - 0.5 * np.cos(np.pi * att)
    sub_env = att * np.exp(-np.maximum(0.0, t - 0.14) / 1.38) * (1.0 - np.clip((t - 3.55) / 0.65, 0.0, 1.0) ** 2)

    # Pure fundamental sub core + warm chest harmonics (2nd & subtle 3rd) so every headphone feels it!
    sub_core = np.sin(phase) * 0.88
    harm2 = np.sin(2.0 * phase + 0.18) * 0.24 * np.exp(-t / 0.95)
    harm3 = np.sin(3.0 * phase + 0.35) * 0.09 * np.exp(-t / 0.45)
    punch_transient = np.sin(2.0 * np.pi * (88.0 * np.exp(-t / 0.045)) * t) * 0.32 * np.exp(-t / 0.065) * att

    mono_low = (sub_core + harm2 + harm3 + punch_transient) * sub_env
    # Gentle musical tube warmth (keeps sub round & massive without harsh digital clipping)
    mono_low = np.tanh(mono_low * 1.25) / np.tanh(1.25)

    # Subtle dark cavernous stereo air bloom (strictly bandpass 170..620 Hz -> zero stereo bass phase cancel!)
    rng = np.random.default_rng(77129)
    air_noise = rng.standard_normal((n, 2))
    sos_bp = butter(2, [170.0, 620.0], btype='bandpass', fs=SR, output='sos')
    air_dark = sosfiltfilt(sos_bp, air_noise, axis=0)
    air_dark /= (np.max(np.abs(air_dark)) + 1e-12)
    air_env = att * np.exp(-t / 1.25) * 0.085

    stereo = np.column_stack([mono_low, mono_low]) + air_dark * air_env[:, None]

    # Strict headphone driver safety: 4th-order Butterworth HPF at 28 Hz eliminates dangerous DC/infrasound
    sos_safe = butter(4, 28.0, btype='highpass', fs=SR, output='sos')
    stereo = sosfiltfilt(sos_safe, stereo, axis=0)
    stereo = fade_edges(stereo, fin_s=0.006, fout_s=0.18)
    stereo = norm_peak(stereo, 0.78)  # -2.16 dBFS safe ceiling

    out_path = AUDIO / 'horror' / 'run_boom.wav'
    write_wav_16(out_path, stereo, sr=SR)
    rms = float(np.sqrt(np.mean(stereo ** 2)))
    peak_win_rms = float(np.sqrt(np.mean(stereo[:int(1.2 * SR)] ** 2)))
    print(f'  run_boom.wav: dur={len(stereo)/SR:.2f}s pk={np.max(np.abs(stereo)):.3f} rms={rms:.4f} drop_rms={peak_win_rms:.4f}')


def _decode_pygame(path: Path) -> tuple[int, np.ndarray]:
    """Decode MP3/AIFF/OGG cleanly to float64 (N, 2) at 44.1 kHz using pygame.mixer (no external ffmpeg needed)."""
    os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
    os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
    import pygame
    if not pygame.mixer.get_init():
        pygame.mixer.pre_init(SR, -16, 2, 512)
        pygame.mixer.init()
    snd = pygame.mixer.Sound(str(path))
    arr = pygame.sndarray.array(snd).astype(np.float64) / 32768.0
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    return SR, arr


# Backwards-compatible alias
_decode_mp3_pygame = _decode_pygame


def _active_speech_rms(x: np.ndarray) -> float:
    """Compute RMS over active vocal frames (> -28 dB of clip peak) so long pauses don't skew gain."""
    mono = x.mean(axis=1) if x.ndim == 2 else x
    pk = float(np.max(np.abs(mono))) + 1e-12
    win = int(0.05 * SR)
    n_blk = max(1, len(mono) // win)
    blk_rms = np.array([float(np.sqrt(np.mean(mono[i * win:(i + 1) * win] ** 2))) for i in range(n_blk)])
    active = blk_rms[blk_rms > pk * 0.04]
    return float(np.sqrt(np.mean(active ** 2))) if len(active) else float(np.sqrt(np.mean(mono ** 2)))


def process_voices():
    """Decode raw_audio/voices/ woman RUN warning + 5 Sarah whispered encounter voice lines."""
    if not VOICES_RAW.exists():
        print('SKIP voices: raw_audio/voices/ directory not found')
        return

    # 1. Full 8.39s woman's fearful "RUN" warning layered directly over run_boom.wav
    run_mp3 = VOICES_RAW / 'fearful-woman-warns-run-voice-line-alesiadavina.mp3'
    if run_mp3.exists():
        sr, x = _decode_mp3_pygame(run_mp3)
        x = to_44k(x, sr)
        # Gentle 70 Hz HPF keeps vocal crisp & prevents sub-bass clash with 42-52 Hz run_boom.wav!
        x = hpf(x, 70.0, order=2)
        x = fade_edges(x, fin_s=0.012, fout_s=0.08)
        x = norm_peak(x, 0.84)
        out_p = AUDIO / 'horror' / 'run_voice.wav'
        write_wav_16(out_p, x, sr=SR)
        print(f'  run_voice.wav: dur={len(x)/SR:.2f}s pk={np.max(np.abs(x)):.3f} active_rms={_active_speech_rms(x):.4f}')

    # 2. Sarah's 10 protagonist reaction voice lines (5 classic + 5 new Fish Audio) -> source/assets/audio/voices/
    # Tuple: (date_tag, substring_needle, output_filename, target_active_rms, peak_cap)
    sarah_map = (
        ('2026-12-20', 'oh-shit', 'sarah_oh_shit.wav', 0.072, 0.68),
        ('2026-12-20', '...fuck', 'sarah_fuck.wav', 0.072, 0.68),
        ('2026-12-20', '...what.mp3', 'sarah_what.wav', 0.072, 0.68),
        ('2026-12-20', 'fucking-ki', 'sarah_kidding.wav', 0.072, 0.68),
        ('2026-12-20', 'what-is-that', 'sarah_what_is_that.wav', 0.074, 0.70),
        ('2026-12-21', "what's-with-that-tree", 'sarah_red_tree.wav', 0.076, 0.68),
        ('2026-12-21', '...whattt', 'sarah_what_soft.wav', 0.072, 0.66),
        ('2026-12-21', 'what-is-that', 'sarah_sees_me.wav', 0.078, 0.72),
        # Terrified Dark Mode shout sits ~+4.5 dB hotter than whispers for raw emotional contrast!
        ('2026-12-21', 'Get-the-fuck-away', 'sarah_get_away.wav', 0.125, 0.82),
        ('2026-12-21', "i'm-fucked", 'sarah_im_fucked.wav', 0.086, 0.74),
    )
    vdir = AUDIO / 'voices'
    vdir.mkdir(parents=True, exist_ok=True)
    mp3s = sorted(VOICES_RAW.glob('Sarah-*.mp3'))
    for date_tag, needle, dst_name, target_rms, pk_cap in sarah_map:
        match = next((p for p in mp3s if date_tag in p.name and needle in p.name), None)
        if match is None:
            print(f'  WARNING: missing Sarah clip matching ({date_tag!r}, {needle!r})')
            continue
        sr, x = _decode_mp3_pygame(match)
        x = to_44k(x, sr)
        # Gentle 75 Hz rumble cut ONLY — zero muffling, 100% raw vocal presence!
        x = hpf(x, 75.0, order=2)
        x -= np.mean(x, axis=0, keepdims=True)
        act_rms = _active_speech_rms(x) + 1e-12
        x *= (target_rms / act_rms)
        pk = float(np.max(np.abs(x)))
        if pk > pk_cap:
            x *= (pk_cap / pk)
        x = fade_edges(x, fin_s=0.015, fout_s=0.06)
        write_wav_16(vdir / dst_name, x, sr=SR)
        print(
            f'  voices/{dst_name:23s} dur={len(x)/SR:.2f}s '
            f'pk={np.max(np.abs(x)):.3f} active_rms={_active_speech_rms(x):.4f}'
        )


def _apply_reverse_reverb(mono: np.ndarray, tail_s: float = 0.58, wet: float = 0.55) -> np.ndarray:
    """Apply classic horror reverse-reverb: convolve forward audio with dark room tail, then reverse!

    Produces unmistakable eerie backward-sucking pre-echo swells into every syllable.
    """
    n_ir = int(tail_s * SR)
    rng = np.random.default_rng(514495)
    t_ir = np.arange(n_ir, dtype=np.float64) / SR
    ir = rng.standard_normal(n_ir) * np.exp(-t_ir / 0.16) * (1.0 - np.exp(-t_ir / 0.012))
    # Dark cave coloration (140..2800 Hz) so the reverse swell feels ghostly, never hissy
    sos_ir = butter(2, [140.0, 2800.0], btype='bandpass', fs=SR, output='sos')
    ir = sosfiltfilt(sos_ir, ir)
    ir /= (np.sqrt(np.sum(ir * ir)) + 1e-12)
    # Fast FFT linear convolution
    n_fft = 1 << int(np.ceil(np.log2(len(mono) + n_ir)))
    conv = np.fft.irfft(np.fft.rfft(mono, n_fft) * np.fft.rfft(ir, n_fft), n_fft)[:len(mono) + n_ir // 2]
    dry_pad = np.zeros_like(conv)
    dry_pad[:len(mono)] = mono
    mixed = dry_pad * (1.0 - wet * 0.35) + conv * wet
    # Reverse AFTER adding reverb so the room tail swells BACKWARDS into every reversed voice onset!
    return mixed[::-1].copy()


def process_mumbling():
    """Extract 6 forward and 6 eerie reverse-reverb backward mumble clips from 514495."""
    src_files = sorted((RAW / 'creatures').glob('*514495*.wav'))
    if not src_files:
        print('SKIP mumbling: no 514495 WAV in raw_audio/creatures/')
        return
    sr, raw = load_wav_float(src_files[0])
    x = to_44k(raw, sr)
    mono = x.mean(axis=1)
    # Minimal DC/sub-rumble cut ONLY (55 Hz) — full untouched vocal clarity!
    mono = hpf(mono, 55.0, order=2)

    # 6 expressive, distinct phrases across the 70.4s recording (aligned to natural quiet valleys)
    spans = (
        (0.70, 5.45),
        (5.90, 11.40),
        (17.20, 22.80),
        (23.00, 29.80),
        (35.80, 42.60),
        (57.20, 65.50),
    )
    out_dir = AUDIO / 'horror'
    for k, (a, b) in enumerate(spans):
        s0, s1 = int(a * SR), min(len(mono), int(b * SR))
        raw_seg = mono[s0:s1].copy()
        seg = fade_edges(raw_seg, fin_s=0.08, fout_s=0.14)
        seg = norm_peak(seg, 0.72)
        write_wav_16(out_dir / f'creature_mumble{k}.wav', seg)

        # True eerie backward speech with reverse-reverb pre-echo swells (unmistakably reversed!)
        rev_raw = _apply_reverse_reverb(raw_seg, tail_s=0.58, wet=0.62)
        rev = fade_edges(rev_raw, fin_s=0.10, fout_s=0.14)
        rev = norm_peak(rev, 0.84)
        write_wav_16(out_dir / f'creature_mumble_rev{k}.wav', rev)
        print(f'  creature_mumble[/_rev]{k}.wav [{a:5.1f}-{b:5.1f}s] dur={len(rev)/SR:.2f}s rms={np.sqrt(np.mean(rev**2)):.4f}')


def process_new_creature_horror():
    """Process 5 user-supplied creature & lake horror recordings (134930, 134931, 134932, 140889, 46284)."""
    cdir = RAW / 'creatures'
    hdir = AUDIO / 'horror'
    hdir.mkdir(parents=True, exist_ok=True)
    sos_safe = butter(4, 28.0, btype='highpass', fs=SR, output='sos')

    # 1. Frozen Lake Red Mode eerie ambient bed (134930 — 97.6% <150 Hz subterranean dread!)
    f_bed = next(cdir.glob('*134930*.wav'), None)
    if f_bed is not None:
        sr, raw = load_wav_float(f_bed)
        x = to_44k(raw, sr)
        if x.shape[1] == 1:
            x = np.column_stack([x[:, 0], x[:, 0]])
        x = sosfiltfilt(sos_safe, x, axis=0)
        # Trim faint 0.6s head/tail margins then wrap seamlessly into a ~43.5s click-free stereo drone
        core = x[int(0.6 * SR):len(x) - int(0.6 * SR)].copy()
        loop = seamless_loop_wrap(core, xf_s=3.2)
        rms = float(np.sqrt(np.mean(loop ** 2))) + 1e-12
        loop *= (0.145 / rms)
        pk = float(np.max(np.abs(loop)))
        if pk > 0.68:
            loop *= (0.68 / pk)
        write_wav_16(hdir / 'lake_red_bed.wav', loop, sr=SR)
        seam = float(np.max(np.abs(loop[-1] - loop[0])))
        print(f'  horror/lake_red_bed.wav (134930): dur={len(loop)/SR:.2f}s ch=2 rms={np.sqrt(np.mean(loop**2)):.4f} pk={np.max(np.abs(loop)):.3f} seam={seam:.5f}')

    # 2. Probabilistic Red Mode monster growl (134931 — never played on Run-card triggers!)
    f_growl = next(cdir.glob('*134931*.wav'), None)
    if f_growl is not None:
        sr, raw = load_wav_float(f_growl)
        x = to_44k(raw, sr)
        if x.shape[1] == 1:
            x = np.column_stack([x[:, 0], x[:, 0]])
        x = sosfiltfilt(sos_safe, x, axis=0)
        x = fade_edges(x, fin_s=0.012, fout_s=0.14)
        x = norm_peak(x, 0.82)
        write_wav_16(hdir / 'redmode_growl.wav', x, sr=SR)
        print(f'  horror/redmode_growl.wav (134931): dur={len(x)/SR:.2f}s ch=2 rms={np.sqrt(np.mean(x**2)):.4f} pk={np.max(np.abs(x)):.3f}')

    # 3. 4 seamless continuous 3D mono monster breathing loops (134932 -> primary creature signature!)
    f_br = next(cdir.glob('*134932*.wav'), None)
    if f_br is not None:
        sr, raw = load_wav_float(f_br)
        x = to_44k(raw, sr)
        mono = hpf(x.mean(axis=1), 38.0, order=2)

        # 4 distinct seamless continuous 3D mono breathing loops across the 95s recording (ZERO silent gaps!)
        loop_spans = (
            (3.2, 23.8),
            (21.2, 44.8),
            (46.0, 68.5),
            (66.0, 91.5),
        )
        for k, (a, b) in enumerate(loop_spans):
            s0, s1 = int(a * SR), min(len(mono), int(b * SR))
            seg = mono[s0:s1].copy()
            lp_b = seamless_loop_wrap(soft_tame_spikes(seg, 5.0), xf_s=1.8)
            rms_b = float(np.sqrt(np.mean(lp_b ** 2))) + 1e-12
            lp_b *= (0.21 / rms_b)
            pk_b = float(np.max(np.abs(lp_b)))
            if pk_b > 0.82:
                lp_b *= (0.82 / pk_b)
            write_wav_16(hdir / f'monster_breath_loop{k}.wav', lp_b, sr=SR)
            seam_b = float(np.max(np.abs(lp_b[-1] - lp_b[0])))
            print(f'  horror/monster_breath_loop{k}.wav [{a:4.1f}-{b:4.1f}s] dur={len(lp_b)/SR:.2f}s rms={np.sqrt(np.mean(lp_b**2)):.4f} pk={np.max(np.abs(lp_b)):.3f} seam={seam_b:.5f}')

    # 4. Crisp 3D mono metallic Scissor Creature shear snaps (140889 AIFF -> scissor_shear0..4.wav)
    f_sh = next(cdir.glob('*140889*'), None)
    if f_sh is not None:
        sr, raw = _decode_pygame(f_sh)
        x = to_44k(raw, sr)
        mono = hpf(x.mean(axis=1), 175.0, order=2)
        # 4 tight crisp metallic snaps synced to blade-close + 1 eerie slide-open-then-snap
        shear_spans = (
            (0.98, 1.38),
            (2.63, 3.02),
            (4.08, 4.48),
            (0.52, 0.82),
            (3.56, 4.48),
        )
        for k, (a, b) in enumerate(shear_spans):
            s0, s1 = int(a * SR), min(len(mono), int(b * SR))
            seg = fade_edges(mono[s0:s1].copy(), fin_s=0.012, fout_s=0.055)
            seg = norm_peak(seg, 0.66 if k < 3 else 0.60)
            write_wav_16(hdir / f'scissor_shear{k}.wav', seg, sr=SR)
            print(f'  horror/scissor_shear{k}.wav  [{a:5.2f}-{b:5.2f}s] dur={len(seg)/SR:.2f}s rms={np.sqrt(np.mean(seg**2)):.4f} pk={np.max(np.abs(seg)):.3f}')

    # 5. Unsettling 3D mono skeletal teeth-chattering bursts + ALWAYS-ON continuous loop for Scissor (46284)
    f_tc = next(cdir.glob('*46284*.wav'), None)
    if f_tc is not None:
        sr, raw = load_wav_float(f_tc)
        x = to_44k(raw, sr)
        mono = hpf(x.mean(axis=1), 165.0, order=2)
        chatter_spans = (
            (0.36, 2.72),
            (8.64, 10.86),
            (10.82, 12.28),
            (12.22, 13.86),
            (1.86, 3.56),
        )
        active_segs = []
        for k, (a, b) in enumerate(chatter_spans):
            s0, s1 = int(a * SR), min(len(mono), int(b * SR))
            seg = soft_tame_spikes(mono[s0:s1].copy(), 4.8)
            seg = fade_edges(seg, fin_s=0.045, fout_s=0.11)
            seg = norm_peak(seg, 0.64)
            write_wav_16(hdir / f'teeth_chatter{k}.wav', seg, sr=SR)
            active_segs.append(seg)
            print(f'  horror/teeth_chatter{k}.wav  [{a:5.2f}-{b:5.2f}s] dur={len(seg)/SR:.2f}s rms={np.sqrt(np.mean(seg**2)):.4f} pk={np.max(np.abs(seg)):.3f}')

        # Stitch active skeletal teeth-chatter bursts with tiny 0.08s crossfades -> relentless continuous 3D Scissor loop!
        xf = int(0.10 * SR)
        order = [active_segs[2], active_segs[3], active_segs[1], active_segs[0], active_segs[4]]
        stitched = order[0].copy()
        for nxt in order[1:]:
            t_xf = np.linspace(0.0, 1.0, xf)
            blend = stitched[-xf:] * np.cos(t_xf * np.pi * 0.5) + nxt[:xf] * np.sin(t_xf * np.pi * 0.5)
            stitched = np.concatenate([stitched[:-xf], blend, nxt[xf:]])
        tc_loop = seamless_loop_wrap(stitched, xf_s=0.22)
        rms_tc = float(np.sqrt(np.mean(tc_loop ** 2))) + 1e-12
        tc_loop *= (0.145 / rms_tc)
        pk_tc = float(np.max(np.abs(tc_loop)))
        if pk_tc > 0.72:
            tc_loop *= (0.72 / pk_tc)
        write_wav_16(hdir / 'teeth_chatter_loop.wav', tc_loop, sr=SR)
        print(f'  horror/teeth_chatter_loop.wav: dur={len(tc_loop)/SR:.2f}s rms={np.sqrt(np.mean(tc_loop**2)):.4f} pk={np.max(np.abs(tc_loop)):.3f}')


def build_biome_atmosphere_audio():
    """Synthesize grounded, organic 3D biome cues: hearth fire, cabin timber creaks, frost cracks, singing ice & ice booms."""
    amb_out = AUDIO / 'ambience'
    fol_out = AUDIO / 'foley'
    hor_out = AUDIO / 'horror'
    rng = np.random.default_rng(20261221)
    sos_safe = butter(4, 28.0, btype='highpass', fs=SR, output='sos')

    def _bp(sig: np.ndarray, lo: float, hi: float, order: int = 2) -> np.ndarray:
        sos = butter(order, [max(25.0, lo), min(hi, SR * 0.44)], btype='bandpass', fs=SR, output='sos')
        return sosfiltfilt(sos, sig, axis=0)

    # 1. Timber Outpost 3D hearth campfire loop (ambience/hearth_fire.wav — mono 18s seamless)
    dur_h = 18.0
    n_h = int((dur_h + 2.5) * SR)
    t_h = np.arange(n_h, dtype=np.float64) / SR
    # Warm low flame convection rumble (48..230 Hz) with slow organic flicker
    flicker = 0.72 + 0.16 * np.sin(2.0 * np.pi * 0.43 * t_h) + 0.12 * np.sin(2.0 * np.pi * 1.17 * t_h + 1.1)
    rumble = _bp(rng.standard_normal(n_h), 48.0, 225.0, order=2) * flicker
    rumble /= (np.std(rumble) + 1e-12)
    hiss = _bp(rng.standard_normal(n_h), 520.0, 2400.0, order=2) * (0.65 + 0.35 * np.sin(2.0 * np.pi * 0.71 * t_h + 0.4))
    hiss /= (np.std(hiss) + 1e-12)
    # Organic resin pops & crackling cedar sparks
    crackles = np.zeros(n_h, dtype=np.float64)
    for _ in range(185):
        pos = int(rng.integers(int(0.1 * SR), n_h - int(0.05 * SR)))
        ln = int(rng.uniform(0.0025, 0.014) * SR)
        tt = np.arange(ln, dtype=np.float64) / SR
        tau = rng.uniform(0.0009, 0.0036)
        amp = float(rng.uniform(0.18, 1.0) ** 1.7)
        burst = rng.standard_normal(ln) * np.exp(-tt / tau) * amp
        crackles[pos:pos + ln] += burst
    crackle_hi = _bp(crackles, 1200.0, 6800.0, order=2)
    crackle_hi /= (np.max(np.abs(crackle_hi)) + 1e-12)
    crackle_mid = _bp(crackles, 320.0, 1200.0, order=2)
    crackle_mid /= (np.max(np.abs(crackle_mid)) + 1e-12)
    hearth_raw = rumble * 0.24 + hiss * 0.055 + crackle_hi * 0.48 + crackle_mid * 0.18
    hearth_raw = sosfiltfilt(sos_safe, hearth_raw)
    hearth = seamless_loop_wrap(hearth_raw, xf_s=2.5)
    hearth = norm_peak(soft_tame_spikes(hearth, 5.4), 0.42)
    write_wav_16(amb_out / 'hearth_fire.wav', hearth, sr=SR)
    print(f'  ambience/hearth_fire.wav: dur={len(hearth)/SR:.2f}s ch=1 rms={np.sqrt(np.mean(hearth**2)):.4f} pk={np.max(np.abs(hearth)):.3f}')

    # 2. Timber Outpost dry log-cabin thermal stress creaks (foley/cabin_creak0..3.wav — mono 3D)
    for k in range(4):
        dur = float(rng.uniform(1.45, 2.25))
        n = int(dur * SR)
        t = np.arange(n, dtype=np.float64) / SR
        slips = np.zeros(n, dtype=np.float64)
        pos_s = 0.09
        rate_s = float(rng.uniform(0.024, 0.048))
        while pos_s < dur - 0.26:
            st = int(pos_s * SR)
            ln = int(rng.uniform(0.003, 0.009) * SR)
            if st + ln < n:
                tt = np.arange(ln, dtype=np.float64) / SR
                slips[st:st + ln] += rng.standard_normal(ln) * np.exp(-tt / 0.0021) * rng.uniform(0.35, 1.0)
            pos_s += rate_s * float(rng.uniform(0.65, 1.50))
            rate_s *= float(rng.uniform(0.95, 1.07))
        f0 = float(rng.uniform(155.0, 265.0))
        wood = (
            _bp(slips, f0 * 0.80, f0 * 1.32, order=2) * 0.82
            + _bp(slips, f0 * 2.05, f0 * 3.10, order=2) * 0.46
            + _bp(slips, 820.0, 2400.0, order=2) * 0.20
        )
        env = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 0.72
        creak = fade_edges(wood * env, fin_s=0.04, fout_s=0.14)
        creak = norm_peak(creak, 0.34)
        write_wav_16(fol_out / f'cabin_creak{k}.wav', creak, sr=SR)
    print('  foley/cabin_creak0..3.wav: generated 4 3D mono sub-zero log cabin creaks')

    # 3. Boreal Taiga sub-zero pine-trunk frost-cracks (foley/frost_crack0..5.wav — mono 3D)
    # Real exploding-sap cryoseism wood split: crisp dry timber snap + hollow trunk knock + cold forest tail
    for k in range(6):
        dur = float(rng.uniform(0.65, 0.98))
        n = int(dur * SR)
        t = np.arange(n, dtype=np.float64) / SR
        split = np.zeros(n, dtype=np.float64)
        # Primary explosive bark/sap fracture + 2-4 tiny splinter echoes within 35 ms
        hit0 = int(0.018 * SR)
        for m in range(int(rng.integers(3, 6))):
            st = hit0 + (0 if m == 0 else int(rng.uniform(0.004, 0.036) * SR))
            ln = int(rng.uniform(0.003, 0.011) * SR)
            if st + ln < n:
                tt = np.arange(ln, dtype=np.float64) / SR
                amp = 1.0 if m == 0 else float(rng.uniform(0.22, 0.58))
                split[st:st + ln] += rng.standard_normal(ln) * np.exp(-tt / rng.uniform(0.0012, 0.0032)) * amp
        # Resonant frozen spruce trunk body (220..680 Hz) + dry brittle splinter (1500..5600 Hz)
        f_tr = float(rng.uniform(230.0, 420.0))
        body = _bp(split, f_tr * 0.72, f_tr * 1.48, order=2) * 0.85
        snap = _bp(split, 1450.0, 5600.0, order=2) * 0.78
        # Subtle cold forest early-reflection tail (dry woody echo fading over 260 ms)
        tail_noise = _bp(rng.standard_normal(n), 280.0, 2200.0, order=2)
        dt_t = np.maximum(0.0, t - 0.022)
        tail = tail_noise * np.exp(-dt_t / float(rng.uniform(0.11, 0.17))) * (t > 0.020) * 0.055
        crack = fade_edges(body + snap + tail, fin_s=0.003, fout_s=0.14)
        crack = norm_peak(crack, float(rng.uniform(0.46, 0.56)))
        write_wav_16(fol_out / f'frost_crack{k}.wav', crack, sr=SR)
    print('  foley/frost_crack0..5.wav: generated 6 3D mono sub-zero boreal pine frost-cracks')

    # 4. Frozen Lake dispersive "singing ice" (foley/ice_sing0..3.wav — mono 3D)
    # Multi-path flexural dispersion across floating black ice: scattered brittle crystal fractures
    # + shimmering resonant glassy downward trails (zero single-sine laser effect!).
    for k in range(4):
        dur = float(3.4 + k * 0.45)
        n = int(dur * SR)
        t = np.arange(n, dtype=np.float64) / SR
        # Underlying brittle ice fracture propagation across the frozen sheet
        frac = np.zeros(n, dtype=np.float64)
        for m in range(36):
            st = int(rng.uniform(0.03, 0.72) * SR)
            ln = int(rng.uniform(0.0012, 0.0065) * SR)
            if st + ln < n:
                tt = np.arange(ln, dtype=np.float64) / SR
                amp = float(rng.uniform(0.20, 1.0) ** 1.5) * np.exp(-st / (0.38 * SR))
                frac[st:st + ln] += rng.standard_normal(ln) * np.exp(-tt / 0.0018) * amp
        brittle = _bp(frac, 1100.0, 6200.0, order=2) * 0.52

        # Multi-mode dispersive ice-plate shimmer (7 staggered, gently detuned glassy flexural waves)
        shimmer = np.zeros(n, dtype=np.float64)
        for m in range(7):
            t_off = float(0.04 + m * rng.uniform(0.025, 0.065))
            tr = np.maximum(0.0, t - t_off)
            f_start = float(rng.uniform(950.0, 2400.0) * (0.85 + 0.08 * k))
            f_end = float(rng.uniform(135.0, 340.0))
            tau_f = float(rng.uniform(0.065, 0.145))
            f_inst = f_end + (f_start - f_end) * np.exp(-tr / tau_f)
            # Subtle narrowband noise FM so it sounds organically woody/glassy instead of synthetic!
            fm = _bp(rng.standard_normal(n), 15.0, 110.0, order=2)
            fm /= (np.std(fm) + 1e-12)
            ph = 2.0 * np.pi * np.cumsum(f_inst + fm * 14.0) / SR
            env_m = (1.0 - np.exp(-tr / 0.015)) * np.exp(-tr / float(rng.uniform(0.28, 0.68))) * (t >= t_off)
            shimmer += np.sin(ph) * env_m * float(rng.uniform(0.14, 0.34))

        # Deep floating-plate groan under the ice sheet (38..115 Hz broadband)
        groan = _bp(rng.standard_normal(n), 38.0, 115.0, order=2)
        groan /= (np.std(groan) + 1e-12)
        groan *= np.exp(-((t - 0.58) / 0.58) ** 2) * 0.28

        sig = np.tanh((shimmer * 0.58 + brittle * 0.65 + groan) * 1.15)
        sig = sosfiltfilt(sos_safe, sig)
        sig = fade_edges(sig, fin_s=0.012, fout_s=0.35)
        sig = norm_peak(sig, 0.36)
        write_wav_16(fol_out / f'ice_sing{k}.wav', sig, sr=SR)
    print('  foley/ice_sing0..3.wav: generated 4 3D mono dispersive frozen-lake singing-ice chirps')

    # 5. Frozen Lake subterranean thermal ice-quake booms (horror/ice_boom0..2.wav — mono 3D heavy bass!)
    # Authentic rolling subterranean thunder under thick black ice (filtered broadband pressure wave, zero kick-sine!).
    for k in range(3):
        dur = float(3.8 + k * 0.55)
        n = int(dur * SR)
        t = np.arange(n, dtype=np.float64) / SR
        # Broadband subterranean pressure roll (34..88 Hz) + secondary distant basin echo (+0.52s)
        raw_r = rng.standard_normal(n)
        roll_lo = _bp(raw_r, 34.0, 82.0, order=3)
        roll_lo /= (np.std(roll_lo) + 1e-12)
        roll_mid = _bp(rng.standard_normal(n), 78.0, 185.0, order=2)
        roll_mid /= (np.std(roll_mid) + 1e-12)

        t_hit = 0.06
        dt1 = np.maximum(0.0, t - t_hit)
        att1 = 0.5 - 0.5 * np.cos(np.pi * np.clip(dt1 / 0.035, 0.0, 1.0))
        env1 = att1 * np.exp(-dt1 / (0.85 + k * 0.16)) * (t >= t_hit)
        dt2 = np.maximum(0.0, t - (0.58 + k * 0.12))
        env2 = (1.0 - np.exp(-dt2 / 0.09)) * np.exp(-dt2 / 1.15) * (t >= (0.58 + k * 0.12)) * 0.55

        # Subtle deep resonant plate thrum anchored around 44-52 Hz (broadband-modulated, zero drum chirp)
        plate = _bp(rng.standard_normal(n), 41.0 + k * 3.0, 56.0 + k * 4.0, order=3)
        plate /= (np.std(plate) + 1e-12)

        # Distant brittle ice-sheet fracture crack running across the surface ahead of the boom
        cr_exc = np.zeros(n, dtype=np.float64)
        for m in range(28):
            st = int(rng.uniform(0.02, 0.45) * SR)
            ln = int(rng.uniform(0.001, 0.005) * SR)
            if st + ln < n:
                cr_exc[st:st + ln] += rng.standard_normal(ln) * float(rng.uniform(0.2, 1.0) ** 1.4)
        cr = _bp(cr_exc, 750.0, 3400.0, order=2)
        cr /= (np.max(np.abs(cr)) + 1e-12)

        boom = (roll_lo * 0.62 + plate * 0.48) * (env1 + env2) + roll_mid * env1 * 0.22 + cr * 0.14
        boom = np.tanh(boom * 1.18) / np.tanh(1.18)
        boom = sosfiltfilt(sos_safe, boom)
        boom = fade_edges(boom, fin_s=0.010, fout_s=0.30)
        boom = norm_peak(boom, 0.64)
        write_wav_16(hor_out / f'ice_boom{k}.wav', boom, sr=SR)
    print('  horror/ice_boom0..2.wav: generated 3 3D mono subterranean heavy-bass frozen-lake booms')


def process_rain_horror():
    """Convert 6-ch 5.1 surround rain+horror track to full-length, ZERO-EQ, ZERO-compression stereo WAV.

    Uses exact ITU-R BS.775-3 linear fold-down:
      L = FL + 0.7071 * C + 0.7071 * SL
      R = FR + 0.7071 * C + 0.7071 * SR
    Preserves ALL 154.3 seconds and 100% full 20Hz-20kHz frequency & dynamic range!
    """
    src_files = sorted((RAW / 'rain').glob('*609035*.wav'))
    if not src_files:
        print('SKIP rain_horror: no 609035 WAV in raw_audio/rain/')
        return
    sr, x = load_wav_float(src_files[0])
    print(f'  Loading raw rain+horror: sr={sr}, shape={x.shape}, dur={len(x)/sr:.2f}s')

    if x.shape[1] >= 6:
        # Exact linear ITU-R BS.775-3 downmix (no EQ, no HPF, no LPF, no compression, no limiting!)
        c_gain = 0.7071067811865476
        L = x[:, 0] + c_gain * x[:, 2] + c_gain * x[:, 4]
        R = x[:, 1] + c_gain * x[:, 2] + c_gain * x[:, 5]
        stereo = np.column_stack([L, R])
    elif x.shape[1] == 2:
        stereo = x.copy()
    else:
        stereo = np.column_stack([x[:, 0], x[:, 0]])

    # Exact linear Kaiser-windowed polyphase resample 48k -> 44.1k (flat +/-0.001 dB up to 20 kHz)
    stereo = to_44k(stereo, sr)

    # Remove DC offset ONLY (mean subtraction, 0 Hz)
    stereo -= np.mean(stereo, axis=0, keepdims=True)

    # Tiny 1.5s boundary-only equal-power wrap so the 154.3s track loops seamlessly with zero click
    # (99.0% of the recording is literally untouched sample-for-sample!)
    xf = int(1.5 * SR)
    n_body = len(stereo) - xf
    body = stereo[:n_body].copy()
    tail = stereo[n_body:].copy()
    t = np.linspace(0.0, 1.0, xf)[:, None]
    body[:xf] = body[:xf] * np.sin(t * np.pi * 0.5) + tail * np.cos(t * np.pi * 0.5)
    body -= np.mean(body, axis=0, keepdims=True)

    # Single constant linear scalar (peak = 0.94, preserves 100% original dynamic range & crest factor!)
    pk = float(np.max(np.abs(body))) + 1e-12
    body *= (0.94 / pk)

    out_path = AUDIO / 'ambience' / 'rain_horror.wav'
    write_wav_16(out_path, body, sr=SR)
    rms = float(np.sqrt(np.mean(body ** 2)))
    seam = float(np.max(np.abs(body[-1] - body[0])))
    print(f'  rain_horror.wav: dur={len(body)/SR:.2f}s ch=2 sr={SR} pk={np.max(np.abs(body)):.4f} rms={rms:.4f} seam={seam:.5f}')


def fix_redtree_space_tracks(backup_dir: Path | None = None):
    """Remove the v15 0..2s double-summed envelope bump and un-muffle buried upper-mid/high harmonics."""
    hdir = AUDIO / 'horror'
    for k in range(2):
        p = hdir / f'redtree_space{k}.wav'
        src_p = (backup_dir / f'redtree_space{k}.wav') if (backup_dir and (backup_dir / f'redtree_space{k}.wav').exists()) else p
        if not src_p.exists():
            continue
        sr, raw = load_wav_float(src_p)
        x = to_44k(raw, sr)
        if x.shape[1] == 1:
            x = np.column_stack([x[:, 0], x[:, 0]])

        # Drop the broken 0..2.2s double-summed crossfade region so the loop has ZERO rhythmic envelope bump!
        start_s = 2.2 if len(x) / SR > 15.0 else 0.0
        s0 = int(start_s * SR)
        clean = x[s0:].copy()
        xf = int(2.2 * SR)
        n_body = len(clean) - xf
        body = clean[:n_body].copy()
        tail = clean[n_body:].copy()
        t = np.linspace(0.0, 1.0, xf)[:, None]
        body[:xf] = body[:xf] * np.sin(t * np.pi * 0.5) + tail * np.cos(t * np.pi * 0.5)
        body -= np.mean(body, axis=0, keepdims=True)

        # Gentle zero-phase periodic FFT rebalance:
        #   - Keeps deep 30-160 Hz cosmic sub-weight intact
        #   - Tames the boxy -4.5 dB 200-420 Hz mud bump
        #   - Smoothly restores buried 700 Hz - 12 kHz eerie cosmic presence (+10 dB smooth shelf)
        #   - ZERO compression, ZERO limiting, ZERO amplitude enveloping!
        n = len(body)
        fr = np.fft.rfftfreq(n, 1.0 / SR)
        mud_dip = 1.0 + (10.0 ** (-4.5 / 20.0) - 1.0) * np.exp(-0.5 * ((np.log2(np.maximum(fr, 20.0) / 260.0)) / 0.70) ** 2)
        hi_shelf = 1.0 + (10.0 ** (10.5 / 20.0) - 1.0) / (1.0 + (780.0 / np.maximum(fr, 1.0)) ** 2.0)
        hi_roll = np.exp(-0.5 * (fr / 17000.0) ** 6)
        hp_dc = np.where(fr > 0.0, 1.0 / np.sqrt(1.0 + (26.0 / np.maximum(fr, 1e-3)) ** 4), 0.0)
        tf = hp_dc * mud_dip * hi_shelf * hi_roll

        out = np.column_stack([
            np.fft.irfft(np.fft.rfft(body[:, c]) * tf, n=n) for c in range(2)
        ])
        out -= np.mean(out, axis=0, keepdims=True)
        # Normalize to strong, natural, un-squashed presence (rms=0.165, peak cap 0.86)
        rms = float(np.sqrt(np.mean(out ** 2))) + 1e-12
        out *= (0.165 / rms)
        pk = float(np.max(np.abs(out)))
        if pk > 0.86:
            out *= (0.86 / pk)

        write_wav_16(p, out, sr=SR)
        # Report 1s RMS stability to verify ZERO artificial envelope/pumping!
        step = SR
        s_rms = [float(np.sqrt(np.mean(out[i:i + step] ** 2))) for i in range(0, len(out) - step + 1, step)]
        ratio = max(s_rms) / max(min(s_rms), 1e-6)
        seam = float(np.max(np.abs(out[-1] - out[0])))
        print(f'  redtree_space{k}.wav: dur={len(out)/SR:.2f}s rms={np.sqrt(np.mean(out**2)):.4f} pk={np.max(np.abs(out)):.3f} seam={seam:.5f} env_max/min={ratio:.2f}x')


def soft_tame_spikes(x: np.ndarray, knee_rms_mult: float = 5.5) -> np.ndarray:
    """Gently round isolated extreme mic spikes (>5.5x RMS) so ambient beds keep rich RMS without clipping."""
    rms = float(np.sqrt(np.mean(x ** 2))) + 1e-12
    lim = rms * knee_rms_mult
    return lim * np.tanh(x / lim)


def process_real_rain_and_droplets():
    """Replace rain beds & synthetic hang-drum droplets with real field recordings (413854, 114521, 810692)."""
    rdir = RAW / 'rain'
    amb_out = AUDIO / 'ambience'
    fol_out = AUDIO / 'foley'
    droplets: list[tuple[np.ndarray, float]] = []

    # 1. Freezing rain falling on snow-covered leaves (413854) -> close outdoor rain.wav + 4 icy droplets
    f_413 = next(rdir.glob('*413854*.wav'), None)
    if f_413 is not None:
        sr, raw = load_wav_float(f_413)
        x = to_44k(raw, sr)
        # Left channel only avoids phase cancellation (stereo_corr = -0.124)
        mono = hpf(x[:, 0].copy(), 155.0, order=4)
        bed = seamless_loop_wrap(soft_tame_spikes(mono, 5.2), xf_s=1.6)
        rms = float(np.sqrt(np.mean(bed ** 2))) + 1e-12
        bed *= (0.052 / rms)
        pk = float(np.max(np.abs(bed)))
        if pk > 0.48:
            bed *= (0.48 / pk)
        write_wav_16(amb_out / 'rain.wav', bed, sr=SR)
        print(f'  ambience/rain.wav (413854): dur={len(bed)/SR:.2f}s ch=1 rms={np.sqrt(np.mean(bed**2)):.4f} pk={np.max(np.abs(bed)):.3f}')
        for seg in _extract_isolated_transients(mono, count=4, pre_s=0.010, post_s=0.145, min_gap_s=0.22, hp_det_hz=1200.0):
            droplets.append((seg, 0.39))

    # 2. Rainfall on hat 2 (114521) -> close stereo outdoors rain_hood.wav + 5 crisp water droplets
    f_114 = next(rdir.glob('*114521*.wav'), None)
    if f_114 is not None:
        sr, raw = load_wav_float(f_114)
        x = to_44k(raw, sr)
        if x.shape[1] == 1:
            x = np.column_stack([x[:, 0], x[:, 0]])
        x_hp = hpf(x, 110.0, order=2)
        bed_st = seamless_loop_wrap(soft_tame_spikes(x_hp[:int(23.5 * SR)].copy(), 5.5), xf_s=1.8)
        rms = float(np.sqrt(np.mean(bed_st ** 2))) + 1e-12
        bed_st *= (0.042 / rms)
        pk = float(np.max(np.abs(bed_st)))
        if pk > 0.44:
            bed_st *= (0.44 / pk)
        write_wav_16(amb_out / 'rain_hood.wav', bed_st, sr=SR)
        print(f'  ambience/rain_hood.wav (114521): dur={len(bed_st)/SR:.2f}s ch=2 rms={np.sqrt(np.mean(bed_st**2)):.4f} pk={np.max(np.abs(bed_st)):.3f}')
        mono_114 = x_hp[:, 0].copy()
        for seg in _extract_isolated_transients(mono_114, count=5, pre_s=0.010, post_s=0.155, min_gap_s=0.35, hp_det_hz=900.0):
            droplets.append((seg, 0.43))

    # 3. Heavy rain on wood (810692) -> Timber Outpost roof/dock rain_roof.wav + 3 woody eave drops
    f_810 = next(rdir.glob('*810692*.wav'), None)
    if f_810 is not None:
        sr, raw = load_wav_float(f_810)
        x = to_44k(raw, sr)
        # Clean single channel, gentle 75 Hz HPF & warm 11.5 kHz LPF to remove phone-mic crispness
        mono_w = lpf(hpf(x[:, 0].copy(), 75.0, order=2), 11500.0, order=2)
        seg_w = _pick_best_rms_window(mono_w, dur_s=26.0, quantile=0.70)
        bed_w = seamless_loop_wrap(soft_tame_spikes(seg_w, 5.2), xf_s=2.0)
        rms = float(np.sqrt(np.mean(bed_w ** 2))) + 1e-12
        bed_w *= (0.056 / rms)
        pk = float(np.max(np.abs(bed_w)))
        if pk > 0.50:
            bed_w *= (0.50 / pk)
        write_wav_16(amb_out / 'rain_roof.wav', bed_w, sr=SR)
        print(f'  ambience/rain_roof.wav (810692): dur={len(bed_w)/SR:.2f}s ch=1 rms={np.sqrt(np.mean(bed_w**2)):.4f} pk={np.max(np.abs(bed_w)):.3f}')
        for seg in _extract_isolated_transients(mono_w, count=3, pre_s=0.010, post_s=0.175, min_gap_s=0.45, hp_det_hz=800.0):
            droplets.append((seg, 0.45))

    # Write exactly 12 real field-recorded mono 3D droplets (droplet00..11.wav)
    if droplets:
        for k in range(12):
            seg, pk_tgt = droplets[k % len(droplets)]
            out_d = norm_peak(seg, pk_tgt)
            write_wav_16(fol_out / f'droplet{k:02d}.wav', out_d, sr=SR)
        print(f'  foley/droplet00..11.wav: wrote 12 REAL field-recorded mono 3D water drops (zero synthesis!)')


def process_real_winds():
    """Process 505999 (heavy-bass howling winter storm) and 69512 (haunting cabin window wind)."""
    wdir = RAW / 'wind'
    amb_out = AUDIO / 'ambience'

    # 1. Howling winter storm (505999) -> ambience/storm_howl.wav (full stereo + deep 35-140 Hz weight!)
    f_505 = next(wdir.glob('*505999*.wav'), None)
    if f_505 is not None:
        sr, raw = load_wav_float(f_505)
        x = to_44k(raw, sr)
        if x.shape[1] == 1:
            x = np.column_stack([x[:, 0], x[:, 0]])
        # Pick rich dynamic 40s storm section (~36..76s), protect only <28 Hz so chesty sub-bass stays massive!
        seg = _pick_best_rms_window(x, dur_s=40.0, quantile=0.88)
        seg = hpf(seg, 28.0, order=4)
        loop = seamless_loop_wrap(seg, xf_s=2.5)
        rms = float(np.sqrt(np.mean(loop ** 2))) + 1e-12
        loop *= (0.105 / rms)
        pk = float(np.max(np.abs(loop)))
        if pk > 0.68:
            loop *= (0.68 / pk)
        write_wav_16(amb_out / 'storm_howl.wav', loop, sr=SR)
        seam = float(np.max(np.abs(loop[-1] - loop[0])))
        print(f'  ambience/storm_howl.wav (505999): dur={len(loop)/SR:.2f}s ch=2 rms={np.sqrt(np.mean(loop**2)):.4f} pk={np.max(np.abs(loop)):.3f} seam={seam:.5f}')

    # 2. Winter wind whistling through window (69512) -> ambience/window_wind.wav (haunting shelter/ridge draft!)
    f_695 = next(wdir.glob('*69512*.mp3'), None)
    if f_695 is not None:
        sr, raw = _decode_mp3_pygame(f_695)
        x = to_44k(raw, sr)
        seg = _pick_best_rms_window(x, dur_s=34.0, quantile=0.88)
        seg = hpf(seg, 85.0, order=2)
        loop = seamless_loop_wrap(seg, xf_s=2.2)
        rms = float(np.sqrt(np.mean(loop ** 2))) + 1e-12
        loop *= (0.068 / rms)
        pk = float(np.max(np.abs(loop)))
        if pk > 0.56:
            loop *= (0.56 / pk)
        write_wav_16(amb_out / 'window_wind.wav', loop, sr=SR)
        seam = float(np.max(np.abs(loop[-1] - loop[0])))
        print(f'  ambience/window_wind.wav (69512): dur={len(loop)/SR:.2f}s ch=2 rms={np.sqrt(np.mean(loop**2)):.4f} pk={np.max(np.abs(loop)):.3f} seam={seam:.5f}')


def process_snow_steps():
    """Slice 883836 real crunchy snow footsteps into 12 3D mono stalker steps & refresh dense00..15."""
    fdir = RAW / 'footsteps'
    f_883 = next(fdir.glob('*883836*.wav'), None)
    if f_883 is None:
        print('SKIP snow_steps: no 883836 WAV in raw_audio/footsteps/')
        return
    sr, raw = load_wav_float(f_883)
    x = to_44k(raw, sr)
    if x.shape[1] == 1:
        x = np.column_stack([x[:, 0], x[:, 0]])
    x = hpf(x, 55.0, order=2)
    mono = x.mean(axis=1)

    # Detect individual walking footstep peaks (~0.55-0.75s cadence in 9.14s file)
    win = int(0.028 * SR)
    env = np.sqrt(np.convolve(mono * mono, np.ones(win) / win, mode='same'))
    th = float(np.percentile(env, 76))
    peaks: list[int] = []
    min_gap = int(0.46 * SR)
    order = np.argsort(env)[::-1]
    for idx in order:
        i = int(idx)
        if env[i] < th:
            break
        if i < int(0.08 * SR) or i > len(mono) - int(0.28 * SR):
            continue
        if any(abs(i - p) < min_gap for p in peaks):
            continue
        peaks.append(i)
        if len(peaks) >= 14:
            break
    peaks.sort()

    fol_out = AUDIO / 'foley'
    pre = int(0.065 * SR)
    post = int(0.295 * SR)
    mono_steps: list[np.ndarray] = []
    stereo_steps: list[np.ndarray] = []
    for p_idx in peaks:
        s0 = max(0, p_idx - pre)
        s1 = min(len(mono), p_idx + post)
        m = fade_edges(mono[s0:s1].copy(), fin_s=0.014, fout_s=0.065)
        st = fade_edges(x[s0:s1].copy(), fin_s=0.014, fout_s=0.065)
        mono_steps.append(m)
        stereo_steps.append(st)

    if not mono_steps:
        print('WARNING: no snow footsteps detected in 883836!')
        return

    # 1. 12 mono 3D HRTF stalker/roamer footsteps (roamer_step00..11.wav)
    rng = np.random.default_rng(883836)
    for k in range(12):
        base = mono_steps[k % len(mono_steps)].copy()
        out_m = norm_peak(base, float(rng.uniform(0.48, 0.56)))
        write_wav_16(fol_out / f'roamer_step{k:02d}.wav', out_m, sr=SR)
    print(f'  foley/roamer_step00..11.wav: sliced {len(mono_steps)} unique real steps -> 12 3D mono stalker steps')

    # 2. Upgrade dense00..15.wav (warm grounded packed snow for player movement)
    for k in range(16):
        base_st = stereo_steps[k % len(stereo_steps)].copy()
        if k >= len(stereo_steps):
            # Subtle speed/timbre variation for extra slots so all 16 are unique
            rate = 1.0 + (0.04 if k % 2 == 0 else -0.04)
            n_new = max(256, int(len(base_st) / rate))
            idx_f = np.linspace(0.0, len(base_st) - 1, n_new)
            base_st = np.column_stack([
                np.interp(idx_f, np.arange(len(base_st)), base_st[:, c]) for c in range(2)
            ])
            base_st = fade_edges(base_st, fin_s=0.014, fout_s=0.060)
        out_d = norm_peak(base_st, float(rng.uniform(0.36, 0.44)))
        write_wav_16(fol_out / f'dense{k:02d}.wav', out_d, sr=SR)
    print(f'  foley/dense00..15.wav: upgraded 16 grounded warm real snow footsteps')


def build_heavy_bass_cues():
    """Synthesize Zimmer / Little Nightmares heavy sub-bass & intricate 808 horror cues.

    Strictly headphone-safe (4th-order 28 Hz HPF, mono below 140 Hz, warm chest harmonics 80-170 Hz,
    controlled <= -2.1 dBFS peak ceiling so heavy bass hits physically without clipping).
    """
    hdir = AUDIO / 'horror'
    sos_safe = butter(4, 28.0, btype='highpass', fs=SR, output='sos')
    # Vocal-safe low air resonance (125..295 Hz): keeps heavy bass cavernous while leaving Sarah's 350-3000 Hz clear!
    sos_air = butter(2, [125.0, 295.0], btype='bandpass', fs=SR, output='sos')
    sos_vox_lp = butter(2, 240.0, btype='lowpass', fs=SR, output='sos')

    # 3 distinct stalker eye-contact / dread sub-drops (stalker_sub0..2.wav)
    configs = (
        # (dur, f_start, f_end, tau_glide, beat_hz, rev_swell_s, seed, mode)
        (4.0, 96.0, 38.0, 0.34, 0.55, 0.0, 44101, '808_gravity'),
        (4.5, 49.0, 39.5, 1.35, 1.85, 0.0, 44102, 'zimmer_brass'),
        (3.8, 84.0, 37.0, 0.26, 0.72, 0.42, 44103, 'reverse_suction'),
    )
    for k, (dur, f0, f1, tau, beat_hz, rev_s, seed, mode) in enumerate(configs):
        n = int(dur * SR)
        t = np.arange(n, dtype=np.float64) / SR
        rng = np.random.default_rng(seed)

        if mode == '808_gravity':
            # Visceral 808 drop: punchy 96->38 Hz glide + warm analog 2nd/3rd harmonics + subtle sub beating
            freq = f1 + (f0 - f1) * np.exp(-t / tau) + 28.0 * np.exp(-t / 0.028)
            ph = 2.0 * np.pi * np.cumsum(freq) / SR
            att = 0.5 - 0.5 * np.cos(np.pi * np.clip(t / 0.018, 0.0, 1.0))
            env = att * np.exp(-np.maximum(0.0, t - 0.12) / 1.45)
            beating = 0.88 + 0.12 * np.sin(2.0 * np.pi * beat_hz * t)
            sub = (
                np.sin(ph) * 0.90
                + np.sin(2.0 * ph + 0.22) * 0.28 * np.exp(-t / 1.15)
                + np.sin(3.0 * ph + 0.45) * 0.11 * np.exp(-t / 0.55)
            ) * env * beating
            sub = np.tanh(sub * 1.35) / np.tanh(1.35)
        elif mode == 'zimmer_brass':
            # Slow dark bowed contrabass / Zimmer dread undertow with dissonant beating & downward pitch sag
            freq_a = f1 + (f0 - f1) * np.exp(-t / tau)
            freq_b = freq_a * 1.038  # eerie minor-second low-end tension shimmer
            pha = 2.0 * np.pi * np.cumsum(freq_a) / SR
            phb = 2.0 * np.pi * np.cumsum(freq_b) / SR
            att = 0.5 - 0.5 * np.cos(np.pi * np.clip(t / 0.22, 0.0, 1.0))
            env = att * np.exp(-np.maximum(0.0, t - 0.55) / 1.65)
            sub = (
                np.sin(pha) * 0.78
                + np.sin(phb) * 0.24
                + np.sin(2.0 * pha + 0.15) * 0.30 * np.exp(-t / 1.40)
                + np.sin(3.0 * pha) * 0.14 * np.exp(-t / 0.95)
            ) * env
            sub = np.tanh(sub * 1.55) / np.tanh(1.55)
        else:
            # Eerie 0.42s reversed suction swell slamming into a massive 808 chest drop!
            t_hit = rev_s
            dt_h = np.maximum(0.0, t - t_hit)
            freq = f1 + (f0 - f1) * np.exp(-dt_h / tau)
            ph = 2.0 * np.pi * np.cumsum(freq) / SR
            pre_env = np.where(t < t_hit, (t / max(t_hit, 1e-4)) ** 2.6 * 0.34, 0.0)
            hit_att = 0.5 - 0.5 * np.cos(np.pi * np.clip(dt_h / 0.014, 0.0, 1.0))
            hit_env = np.where(t >= t_hit, hit_att * np.exp(-np.maximum(0.0, dt_h - 0.09) / 1.30), 0.0)
            env = pre_env + hit_env
            sub = (
                np.sin(ph) * 0.88
                + np.sin(2.0 * ph + 0.20) * 0.26 * np.exp(-dt_h / 0.95)
                + np.sin(3.0 * ph) * 0.10 * np.exp(-dt_h / 0.45)
            ) * env
            sub = np.tanh(sub * 1.38) / np.tanh(1.38)

        # Dark cavernous stereo air resonance (125..295 Hz only -> sub stays phase-locked mono, Sarah's voice stays clear!)
        air = sosfiltfilt(sos_air, rng.standard_normal((n, 2)), axis=0)
        air /= (np.max(np.abs(air)) + 1e-12)
        air_env = np.exp(-np.maximum(0.0, t - rev_s) / 1.40) * 0.085
        sub_clean = sosfiltfilt(sos_vox_lp, sub)
        stereo = np.column_stack([sub_clean, sub_clean]) + air * air_env[:, None]
        stereo = sosfiltfilt(sos_safe, stereo, axis=0)
        stereo = fade_edges(stereo, fin_s=0.008, fout_s=0.22)
        stereo = norm_peak(stereo, 0.78)  # -2.16 dBFS safe ceiling
        write_wav_16(hdir / f'stalker_sub{k}.wav', stereo, sr=SR)
        print(f'  horror/stalker_sub{k}.wav ({mode}): dur={dur:.2f}s pk={np.max(np.abs(stereo)):.3f} rms={np.sqrt(np.mean(stereo**2)):.4f}')

    # Seamless 16.0s Red Tree brooding heavy sub-bass & intricate dark pulse loop (horror/redtree_sub_loop.wav)
    dur_l = 16.0
    n_l = int(dur_l * SR)
    t_l = np.arange(n_l, dtype=np.float64) / SR
    # Integer cycles over 16.0s -> 100% mathematically seamless zero-click loop!
    # 39.0 Hz (624 cycles), 58.5 Hz dark fifth (936 cycles), 78.0 Hz warm octave (1248 cycles)
    ph1 = 2.0 * np.pi * (624.0 / dur_l) * t_l
    ph_f = 2.0 * np.pi * (936.0 / dur_l) * t_l
    ph2 = 2.0 * np.pi * (1248.0 / dur_l) * t_l
    # Slow visceral 4-beat breathing pressure wave + subtle tension tremor (all integer cycles/16s)
    pulse = 0.72 + 0.20 * np.sin(2.0 * np.pi * (4.0 / dur_l) * t_l) + 0.08 * np.sin(2.0 * np.pi * (9.0 / dur_l) * t_l + 0.7)
    sub_l = (np.sin(ph1) * 0.80 + np.sin(ph_f + 0.3) * 0.16 + np.sin(ph2 + 0.15) * 0.22) * pulse
    sub_l = np.tanh(sub_l * 1.28) / np.tanh(1.28)

    # Subtle intricate dark stereo sub-texture (130..275 Hz wrapped seamlessly — leaves Sarah's vocal formants untouched!)
    rng_l = np.random.default_rng(99317)
    raw_tex = rng_l.standard_normal((n_l + SR * 2, 2))
    sos_dark = butter(2, [130.0, 275.0], btype='bandpass', fs=SR, output='sos')
    tex = sosfiltfilt(sos_dark, raw_tex, axis=0)
    tex = seamless_loop_wrap(tex, xf_s=2.0)[:n_l]
    tex /= (np.max(np.abs(tex)) + 1e-12)
    tex *= 0.062 * (0.65 + 0.35 * np.sin(2.0 * np.pi * (3.0 / dur_l) * t_l))[:, None]

    loop_st = np.column_stack([sub_l, sub_l]) + tex
    # Exact periodic FFT 28 Hz driver-protection HPF + gentle 260 Hz vocal-clearing LPF -> ZERO boundary click!
    fr_l = np.fft.rfftfreq(n_l, 1.0 / SR)
    hp_per = np.where(fr_l > 0.0, 1.0 / np.sqrt(1.0 + (28.0 / np.maximum(fr_l, 1e-3)) ** 8), 0.0)
    lp_per = 1.0 / np.sqrt(1.0 + (fr_l / 260.0) ** 4)
    tf_per = hp_per * lp_per
    loop_st = np.column_stack([
        np.fft.irfft(np.fft.rfft(loop_st[:, c]) * tf_per, n=n_l) for c in range(2)
    ])
    loop_st -= np.mean(loop_st, axis=0, keepdims=True)
    rms_l = float(np.sqrt(np.mean(loop_st ** 2))) + 1e-12
    loop_st *= (0.19 / rms_l)
    pk_l = float(np.max(np.abs(loop_st)))
    if pk_l > 0.68:
        loop_st *= (0.68 / pk_l)
    write_wav_16(hdir / 'redtree_sub_loop.wav', loop_st, sr=SR)
    seam_l = float(np.max(np.abs(loop_st[-1] - loop_st[0])))
    print(f'  horror/redtree_sub_loop.wav: dur={dur_l:.2f}s pk={np.max(np.abs(loop_st)):.3f} rms={np.sqrt(np.mean(loop_st**2)):.4f} seam={seam_l:.5f}')


def main():
    print('1. Processing unmasked outdoor breathing + WSOLA pitch-preserved fast breath (492147)...')
    process_breathing()
    print('2. Processing creature forward & backward mumbling (514495)...')
    process_mumbling()
    print('3. Processing full-range 5.1 -> stereo rain & dark-forest horror ambience (609035)...')
    process_rain_horror()
    print('4. Processing REAL rain beds (413854, 114521, 810692) & 12 REAL 3D water droplets...')
    process_real_rain_and_droplets()
    print('5. Processing REAL winter storm howl (505999) & cabin window wind draft (69512)...')
    process_real_winds()
    print('6. Processing REAL crunchy snow footsteps (883836) for stalkers & dense snow...')
    process_snow_steps()
    print('7. Building Zimmer / Little Nightmares heavy sub-bass & 808 horror cues...')
    build_run_boom()
    build_heavy_bass_cues()
    print('8. Processing 5 new creature & Frozen Lake Red Mode horror recordings...')
    process_new_creature_horror()
    print('9. Building organic biome acoustic foley (hearth, cabin creaks, frost cracks, singing ice, ice booms)...')
    build_biome_atmosphere_audio()
    print('10. Decoding woman RUN warning & all 10 Sarah protagonist voice lines...')
    process_voices()
    if '--refix-redtree' in sys.argv:
        print('11. Refixing Red Tree space-horror tracks...')
        fix_redtree_space_tracks()
    print('Done!')


if __name__ == '__main__':
    main()
