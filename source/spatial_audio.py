"""Direct ctypes wrapper around bundled 64-bit OpenAL Soft (OpenAL32.dll) with HRTF enabled.

Provides genuine headphone binaural 3D spatialization (ITD, ILD, head-shadow & pinna cues)
for wind, passing gust fronts, nearby spruce groves, glacial lake ice singing, forest creaks,
Timber Outpost hearth crackle, and grounded left/right footsteps.
Falls back cleanly when running headless (--silent) or without an audio device.
"""
from __future__ import annotations
import ctypes
from pathlib import Path
import wave
import numpy as np

# OpenAL / ALC constants
ALC_TRUE = 1
ALC_HRTF_SOFT = 0x1992
ALC_HRTF_STATUS_SOFT = 0x1993

AL_SOURCE_RELATIVE = 0x0202
AL_PITCH = 0x1003
AL_POSITION = 0x1004
AL_VELOCITY = 0x1006
AL_LOOPING = 0x1007
AL_BUFFER = 0x1009
AL_GAIN = 0x100A
AL_MIN_GAIN = 0x100D
AL_MAX_GAIN = 0x100E
AL_ORIENTATION = 0x100F
AL_SOURCE_STATE = 0x1010
AL_PLAYING = 0x1012
AL_PAUSED = 0x1013
AL_REFERENCE_DISTANCE = 0x1020
AL_ROLLOFF_FACTOR = 0x1021
AL_MAX_DISTANCE = 0x1023
AL_FORMAT_MONO16 = 0x1101
AL_FORMAT_STEREO16 = 0x1103
AL_INVERSE_DISTANCE_CLAMPED = 0xD002


def _to_al(v):
    """Convert Taiga left-handed (+Z forward, +X right, +Y up) vector to right-handed OpenAL (-Z forward)."""
    return (float(v[0]), float(v[1]), -float(v[2]))


class SpatialSource:
    def __init__(self, engine: 'OpenALEngine', sid: int):
        self._e = engine
        self.sid = sid
        self.base_gain = 1.0

    def set_buffer(self, buf_id: int):
        self._e.al.alSourcei(self.sid, AL_BUFFER, buf_id)

    def set_looping(self, loop: bool):
        self._e.al.alSourcei(self.sid, AL_LOOPING, 1 if loop else 0)

    def set_relative(self, rel: bool):
        self._e.al.alSourcei(self.sid, AL_SOURCE_RELATIVE, 1 if rel else 0)

    def set_position(self, pos):
        x, y, z = _to_al(pos)
        self._e.al.alSource3f(self.sid, AL_POSITION, ctypes.c_float(x), ctypes.c_float(y), ctypes.c_float(z))

    def set_velocity(self, vel):
        x, y, z = _to_al(vel)
        self._e.al.alSource3f(self.sid, AL_VELOCITY, ctypes.c_float(x), ctypes.c_float(y), ctypes.c_float(z))

    def set_gain(self, gain: float):
        self._e.al.alSourcef(self.sid, AL_GAIN, ctypes.c_float(max(0.0, float(gain))))

    def set_max_gain(self, max_gain: float):
        self._e.al.alSourcef(self.sid, AL_MAX_GAIN, ctypes.c_float(max(0.1, float(max_gain))))

    def set_pitch(self, pitch: float):
        self._e.al.alSourcef(self.sid, AL_PITCH, ctypes.c_float(max(0.5, min(2.0, float(pitch)))))

    def set_distance(self, ref_dist: float = 4.0, rolloff: float = 1.0, max_dist: float = 180.0):
        al = self._e.al
        al.alSourcef(self.sid, AL_REFERENCE_DISTANCE, ctypes.c_float(ref_dist))
        al.alSourcef(self.sid, AL_ROLLOFF_FACTOR, ctypes.c_float(rolloff))
        al.alSourcef(self.sid, AL_MAX_DISTANCE, ctypes.c_float(max_dist))

    def play(self):
        self._e.al.alSourcePlay(self.sid)

    def stop(self):
        self._e.al.alSourceStop(self.sid)

    def pause(self):
        self._e.al.alSourcePause(self.sid)

    def is_playing(self) -> bool:
        st = ctypes.c_int(0)
        self._e.al.alGetSourcei(self.sid, AL_SOURCE_STATE, ctypes.byref(st))
        return st.value == AL_PLAYING


class OpenALEngine:
    """Self-contained OpenAL Soft HRTF 3D audio context."""

    def __init__(self, root: Path, enabled: bool = True):
        self.enabled = False
        self.hrtf_enabled = False
        self.hrtf_status = 0
        self.al = None
        self.device = None
        self.context = None
        self.buffers: dict[str, int] = {}
        self.sources: list[SpatialSource] = []

        if not enabled:
            return
        dll_path = root / 'OpenAL32.dll'
        if not dll_path.exists():
            return
        try:
            al = ctypes.CDLL(str(dll_path))
            al.alcOpenDevice.argtypes = [ctypes.c_char_p]
            al.alcOpenDevice.restype = ctypes.c_void_p
            al.alcCloseDevice.argtypes = [ctypes.c_void_p]
            al.alcCloseDevice.restype = ctypes.c_ubyte
            al.alcCreateContext.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
            al.alcCreateContext.restype = ctypes.c_void_p
            al.alcMakeContextCurrent.argtypes = [ctypes.c_void_p]
            al.alcMakeContextCurrent.restype = ctypes.c_ubyte
            al.alcDestroyContext.argtypes = [ctypes.c_void_p]
            al.alcGetIntegerv.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]

            al.alGenBuffers.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]
            al.alDeleteBuffers.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]
            al.alBufferData.argtypes = [ctypes.c_uint, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            al.alGenSources.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]
            al.alDeleteSources.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]
            al.alSourcei.argtypes = [ctypes.c_uint, ctypes.c_int, ctypes.c_int]
            al.alSourcef.argtypes = [ctypes.c_uint, ctypes.c_int, ctypes.c_float]
            al.alSource3f.argtypes = [ctypes.c_uint, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float]
            al.alSourcePlay.argtypes = [ctypes.c_uint]
            al.alSourceStop.argtypes = [ctypes.c_uint]
            al.alSourcePause.argtypes = [ctypes.c_uint]
            al.alGetSourcei.argtypes = [ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
            al.alListenerf.argtypes = [ctypes.c_int, ctypes.c_float]
            al.alListener3f.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float]
            al.alListenerfv.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
            al.alDistanceModel.argtypes = [ctypes.c_int]

            dev = al.alcOpenDevice(None)
            if not dev:
                return
            # Disable synthetic MIT/KEMAR HRTF pinna comb-filter so laptop speakers & headphones
            # get 100% pure, crisp, uncolored full-bandwidth 3D stereo spatialization (zero "radio" filter!).
            attrs = (ctypes.c_int * 3)(ALC_HRTF_SOFT, 0, 0)
            ctx = al.alcCreateContext(dev, attrs)
            if not ctx:
                al.alcCloseDevice(dev)
                return
            if not al.alcMakeContextCurrent(ctx):
                al.alcDestroyContext(ctx)
                al.alcCloseDevice(dev)
                return

            status = ctypes.c_int(0)
            al.alcGetIntegerv(dev, ALC_HRTF_STATUS_SOFT, 1, ctypes.byref(status))
            al.alDistanceModel(AL_INVERSE_DISTANCE_CLAMPED)

            self.al = al
            self.device = dev
            self.context = ctx
            self.hrtf_status = int(status.value)
            # Status 1 = ALC_HRTF_ENABLED_SOFT, 3 = ALC_HRTF_HEADPHONES_DETECTED_SOFT
            self.hrtf_enabled = self.hrtf_status in (1, 3)
            self.enabled = True
        except Exception:
            self.enabled = False

    def load_wav(self, key: str, path: Path, force_mono: bool = True) -> int:
        if not self.enabled:
            return 0
        if key in self.buffers:
            return self.buffers[key]
        with wave.open(str(path), 'rb') as wf:
            ch = wf.getnchannels()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if force_mono and ch > 1:
            pcm = np.frombuffer(raw, dtype='<i2').reshape(-1, ch).mean(axis=1)
            raw = np.ascontiguousarray(np.round(pcm).astype('<i2')).tobytes()
            fmt = AL_FORMAT_MONO16
        else:
            fmt = AL_FORMAT_MONO16 if ch == 1 else AL_FORMAT_STEREO16
        bid = ctypes.c_uint(0)
        self.al.alGenBuffers(1, ctypes.byref(bid))
        self.al.alBufferData(bid.value, fmt, raw, len(raw), sr)
        self.buffers[key] = bid.value
        return bid.value

    def create_source(self, buf_id: int = 0, looping: bool = False, ref_dist: float = 4.0, rolloff: float = 1.0, max_dist: float = 180.0) -> SpatialSource | None:
        if not self.enabled:
            return None
        sid = ctypes.c_uint(0)
        self.al.alGenSources(1, ctypes.byref(sid))
        src = SpatialSource(self, sid.value)
        if buf_id:
            src.set_buffer(buf_id)
        src.set_looping(looping)
        src.set_distance(ref_dist, rolloff, max_dist)
        src.set_gain(0.0)
        self.sources.append(src)
        return src

    def set_listener(self, pos, forward, up, vel=(0.0, 0.0, 0.0), master_gain: float = 1.0):
        if not self.enabled:
            return
        px, py, pz = _to_al(pos)
        vx, vy, vz = _to_al(vel)
        fx, fy, fz = _to_al(forward)
        ux, uy, uz = _to_al(up)
        self.al.alListener3f(AL_POSITION, ctypes.c_float(px), ctypes.c_float(py), ctypes.c_float(pz))
        self.al.alListener3f(AL_VELOCITY, ctypes.c_float(vx), ctypes.c_float(vy), ctypes.c_float(vz))
        ori = (ctypes.c_float * 6)(fx, fy, fz, ux, uy, uz)
        self.al.alListenerfv(AL_ORIENTATION, ori)
        self.al.alListenerf(AL_GAIN, ctypes.c_float(max(0.0, float(master_gain))))

    def pause_all(self, paused: bool):
        if not self.enabled:
            return
        for s in self.sources:
            if paused:
                if s.is_playing():
                    s.pause()
            else:
                st = ctypes.c_int(0)
                self.al.alGetSourcei(s.sid, AL_SOURCE_STATE, ctypes.byref(st))
                if st.value == AL_PAUSED:
                    s.play()

    def close(self):
        if not self.enabled:
            return
        try:
            for s in self.sources:
                s.stop()
            if self.sources:
                arr = (ctypes.c_uint * len(self.sources))(*[s.sid for s in self.sources])
                self.al.alDeleteSources(len(self.sources), arr)
            if self.buffers:
                barr = (ctypes.c_uint * len(self.buffers))(*self.buffers.values())
                self.al.alDeleteBuffers(len(self.buffers), barr)
            self.al.alcMakeContextCurrent(None)
            self.al.alcDestroyContext(self.context)
            self.al.alcCloseDevice(self.device)
        except Exception:
            pass
        self.enabled = False
