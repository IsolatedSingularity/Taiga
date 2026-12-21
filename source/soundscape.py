"""3D Binaural / Stereo Winter Soundscape powered by bundled OpenAL Soft.

Full-bandwidth real-world CC0 field recordings:
  - Directional upwind wind & snowstorm powder hiss + sweeping 3D gust fronts
  - Nearby 3D spruce/pine grove foliage rustle + real falling snow/ice sloughs
  - Full-range unmodified 5.1->stereo Cold Rain + Dark Forest Horror ambience
    paired with 3D spatial water droplets & Timber Outpost rain-on-roof resonance
  - Real Frozen Lake thermal ice fractures echoing across the black ice basin
  - Real grounded 3D footsteps (snow, deep powder, dense trail, sub-zero squeak, wet slush,
    frozen lake ice, timber/stone porch) + jump push-off & heavy surface-aware landings
  - Real outdoor human breathing (492147 slow-breathing-outside) synced 1:1 to cold breath vapor
  - Per-roamer 3D spatial creature vocalizations: eerie forward mumbling while wandering,
    switching to unsettling time-reversed backward mumbling when converging & staring in Dark Mode
  - Full-range, un-enveloped Red Tree space-horror loops (track 0 or 1, never squashed)
  - Subtle found mechanical UI clicks + glacial TAIGA boot-slam impact
"""
from __future__ import annotations
import math
import random
import numpy as np
import pygame
from audio_mix import play_at
from biomes import LAKE_LEVEL, radio_world_pos
from paths import audio_dir
from spatial_audio import OpenALEngine

OUTPUT_GAIN = 0.72
CHANNEL_COUNT = 32


class WinterSoundscape:
    def __init__(self, root, silent: bool = False):
        self.root = root
        self.silent = silent
        self.enabled = pygame.mixer.get_init() is not None
        self.al = OpenALEngine(root, enabled=not silent)
        self.hrtf_active = self.al.enabled and self.al.hrtf_enabled

        self.age = 0.0
        self.next_ice_crack = 9.0
        self.next_forest_cue = 12.0
        self.next_droplet = 0.5
        self.ice_events = 0
        self.forest_events = 0
        self.droplet_events = 0
        self.rain = 0.0
        self.master = 0.0
        self.mute = True
        self.rng = random.Random(519502)

        # Passing 3D wind-gust sweep state
        self.gust_side = 1.0
        self.gust_offset = 6.5
        self.gust_active_t = 0.0
        self.gust_duration = 7.5
        self.gust_cooldown = 3.0

        # Footstep / jump / breath state
        self.last_step = -1
        self.last_dense = -1
        self.foot = 0
        self.count = 0
        self.soft_count = 0
        self.dense_count = 0
        self.jump_count = 0
        self.breath_count = 0
        self.fast_breath_count = 0
        self.mumble_count = 0
        self.mumble_rev_count = 0
        self.run_events_played = 0
        self.sarah_voice_count = 0
        self.step_duck = 0.0

        amb_dir = audio_dir('ambience', root)
        foley_dir = audio_dir('foley', root)
        horror_dir = audio_dir('horror', root)
        music_dir = audio_dir('music', root)
        voices_dir = audio_dir('voices', root)

        self.al_steps = []
        self.al_soft = []
        self.al_dense = []
        self.al_wet = []
        self.al_squeak = []
        self.al_ice = []
        self.al_wood = []
        self.al_jump_push = []
        self.al_land = {'snow': [], 'ice': [], 'wood': []}
        self.al_breath_in = []
        self.al_breath_out = []
        self.al_breath_fast_in = []
        self.al_breath_fast_out = []
        self.al_ice_crack = []
        self.al_slough = []
        self.al_droplets = []
        self.al_horror_swell = []
        self.al_redtree = []
        self.redtree_active_idx = -1
        self.al_creature_chatter = []
        self.al_creature_growl = 0
        self.al_creature_cosmic = 0
        self.al_creature_mumble = []
        self.al_creature_mumble_rev = []
        self.al_roamer_srcs = []
        self.roamer_next_mumble = [2.5 + i * 1.4 for i in range(8)]
        self.roamer_was_dark = False
        self.al_event_creature = None
        self.al_aurora_hollow = None
        self.al_rain_horror = None
        self.al_rain_far = None
        self.al_rain_reflect = None
        self.aurora_time = 0.0
        self.al_void = None
        self.al_radio = None
        self.al_event_horror = None
        self.al_ui = {}
        self.al_ui_src = None
        self.al_boom_buf = 0
        self.al_boom_src = None
        self.al_run_boom_buf = 0
        self.al_run_boom_src = None
        self.al_run_voice_buf = 0
        self.al_run_voice_src = None
        self.al_sarah_bufs = {}
        self.al_sarah_src = None
        self.al_breath_src = None
        self.pg_ui = {}
        self.pg_boom = None
        self.pg_run_boom = None
        self.pg_run_voice = None
        self.pg_sarah = {}
        self.step_pool = []
        self.step_pool_idx = 0
        self.drop_pool = []
        self.drop_pool_idx = 0

        if self.al.enabled:
            self.al_air_up = self.al.create_source(self.al.load_wav('air_mono', amb_dir / 'air_mono.wav'), looping=True, ref_dist=5.0, rolloff=0.65)
            self.al_air_back = self.al.create_source(self.al.load_wav('air_mono', amb_dir / 'air_mono.wav'), looping=True, ref_dist=6.0, rolloff=0.55)
            self.al_powder = self.al.create_source(self.al.load_wav('powder_mono', amb_dir / 'powder_mono.wav'), looping=True, ref_dist=4.0, rolloff=0.75)
            self.al_gust = self.al.create_source(self.al.load_wav('gust_sweep', amb_dir / 'gust_sweep.wav'), looping=True, ref_dist=6.0, rolloff=1.05, max_dist=70.0)

            self.al_pine_a = self.al.create_source(self.al.load_wav('pines_mono', amb_dir / 'pines_mono.wav'), looping=True, ref_dist=5.5, rolloff=1.0, max_dist=55.0)
            self.al_pine_b = self.al.create_source(self.al.load_wav('pines_mono', amb_dir / 'pines_mono.wav'), looping=True, ref_dist=5.5, rolloff=1.0, max_dist=55.0)
            self.al_pine_b.set_pitch(0.93)

            # Full-range, UNMODIFIED 5.1->stereo Cold Rain + Dark Forest Horror Ambience!
            # Head-relative stereo (zero mono collapse, zero distance rolloff, zero EQ/filtering!)
            if (amb_dir / 'rain_horror.wav').exists():
                self.al_rain_horror = self.al.create_source(
                    self.al.load_wav('rain_horror', amb_dir / 'rain_horror.wav', force_mono=False),
                    looping=True, ref_dist=1.0, rolloff=0.0,
                )
                self.al_rain_horror.set_relative(True)
                self.al_rain_horror.set_position((0.0, 0.0, 0.0))
                self.al_rain_horror.set_max_gain(2.0)

            # Subtle localized foreground rain detail & Timber Outpost roof resonance layered cleanly
            self.al_rain = self.al.create_source(self.al.load_wav('rain', amb_dir / 'rain.wav', force_mono=True), looping=True, ref_dist=4.5, rolloff=0.45)
            self.al_rain_roof = self.al.create_source(self.al.load_wav('rain_roof', amb_dir / 'rain_roof.wav', force_mono=True), looping=True, ref_dist=3.2, rolloff=0.65)
            if (amb_dir / 'rain_far.wav').exists():
                self.al_rain_far = self.al.create_source(self.al.load_wav('rain_far', amb_dir / 'rain_far.wav', force_mono=True), looping=True, ref_dist=7.0, rolloff=0.35)
            if (amb_dir / 'rain_reflect.wav').exists():
                self.al_rain_reflect = self.al.create_source(self.al.load_wav('rain_reflect', amb_dir / 'rain_reflect.wav', force_mono=True), looping=True, ref_dist=5.5, rolloff=0.55)

            self.al_aurora = self.al.create_source(self.al.load_wav('aurora_mono', amb_dir / 'aurora_mono.wav'), looping=True, ref_dist=18.0, rolloff=0.22)
            if (amb_dir / 'aurora_hollow.wav').exists():
                self.al_aurora_hollow = self.al.create_source(self.al.load_wav('aurora_hollow', amb_dir / 'aurora_hollow.wav', force_mono=False), looping=True, ref_dist=1.0, rolloff=0.0)
                self.al_aurora_hollow.set_relative(True)
                self.al_aurora_hollow.set_position((0.0, 0.0, 0.0))

            # Subtle 3D horror/unease layers + roaming creature vocal banks
            if (horror_dir / 'horror_void.wav').exists():
                self.al_void = self.al.create_source(self.al.load_wav('horror_void', horror_dir / 'horror_void.wav'), looping=True, ref_dist=22.0, rolloff=0.55, max_dist=280.0)
            if (horror_dir / 'horror_radio.wav').exists():
                self.al_radio = self.al.create_source(self.al.load_wav('horror_radio', horror_dir / 'horror_radio.wav'), looping=True, ref_dist=1.2, rolloff=1.35, max_dist=14.0)
            self.al_event_horror = self.al.create_source(looping=False, ref_dist=16.0, rolloff=0.75, max_dist=160.0)
            self.al_horror_swell = [self.al.load_wav(f'horror_swell{k}', horror_dir / f'horror_swell{k}.wav') for k in range(3) if (horror_dir / f'horror_swell{k}.wav').exists()]
            self.al_event_creature = self.al.create_source(looping=False, ref_dist=12.0, rolloff=0.80, max_dist=140.0)
            self.al_creature_chatter = [self.al.load_wav(f'creature_chatter{k}', horror_dir / f'creature_chatter{k}.wav', force_mono=True) for k in range(3) if (horror_dir / f'creature_chatter{k}.wav').exists()]
            if (horror_dir / 'creature_growl.wav').exists():
                self.al_creature_growl = self.al.load_wav('creature_growl', horror_dir / 'creature_growl.wav', force_mono=True)
            if (horror_dir / 'creature_cosmic.wav').exists():
                self.al_creature_cosmic = self.al.load_wav('creature_cosmic', horror_dir / 'creature_cosmic.wav', force_mono=True)

            # New creature mumbling bank (forward for neutral wandering, time-reversed for Dark Mode staring!)
            self.al_creature_mumble = [
                self.al.load_wav(f'creature_mumble{k}', horror_dir / f'creature_mumble{k}.wav', force_mono=True)
                for k in range(6) if (horror_dir / f'creature_mumble{k}.wav').exists()
            ]
            self.al_creature_mumble_rev = [
                self.al.load_wav(f'creature_mumble_rev{k}', horror_dir / f'creature_mumble_rev{k}.wav', force_mono=True)
                for k in range(6) if (horror_dir / f'creature_mumble_rev{k}.wav').exists()
            ]
            # 8 dedicated 3D OpenAL sources so ALL 8 dwellers on the map mumble spatially (and backward-mumble in Dark Mode!)
            for _ in range(8):
                rsrc = self.al.create_source(looping=False, ref_dist=4.2, rolloff=0.78, max_dist=92.0)
                rsrc.set_max_gain(1.8)
                self.al_roamer_srcs.append(rsrc)

            # Two distinct, full-range, un-enveloped stereo space-horror loops for the Red Tree!
            # Started on demand (not looping silently from t=0) and allowed full headroom (max_gain=2.0).
            for k in range(2):
                rtp = horror_dir / f'redtree_space{k}.wav'
                if rtp.exists():
                    s_rt = self.al.create_source(self.al.load_wav(f'redtree_space{k}', rtp, force_mono=False), looping=True, ref_dist=1.0, rolloff=0.0)
                    s_rt.set_relative(True)
                    s_rt.set_position((0.0, 0.0, 0.0))
                    s_rt.set_max_gain(2.0)
                    self.al_redtree.append(s_rt)

            # Natural unmasked outdoor human breathing + pitch-preserved WSOLA fast breathing (zero chipmunk!)
            self.al_breath_src = self.al.create_source(looping=False, ref_dist=1.0, rolloff=0.0)
            self.al_breath_src.set_relative(True)
            self.al_breath_src.set_position((0.0, 0.0, 0.0))
            self.al_breath_src.set_max_gain(1.4)
            self.al_breath_in = [self.al.load_wav(f'breath_in{k}', foley_dir / f'breath_in{k}.wav', force_mono=False) for k in range(3) if (foley_dir / f'breath_in{k}.wav').exists()]
            self.al_breath_out = [self.al.load_wav(f'breath_out{k}', foley_dir / f'breath_out{k}.wav', force_mono=False) for k in range(3) if (foley_dir / f'breath_out{k}.wav').exists()]
            self.al_breath_fast_in = [self.al.load_wav(f'breath_fast_in{k}', foley_dir / f'breath_fast_in{k}.wav', force_mono=False) for k in range(3) if (foley_dir / f'breath_fast_in{k}.wav').exists()]
            self.al_breath_fast_out = [self.al.load_wav(f'breath_fast_out{k}', foley_dir / f'breath_fast_out{k}.wav', force_mono=False) for k in range(3) if (foley_dir / f'breath_fast_out{k}.wav').exists()]

            # Head-relative deep 43-54 Hz sub-bass Run boom + full 8.39s woman's warning voice line
            rboom_p = horror_dir / 'run_boom.wav'
            if rboom_p.exists():
                self.al_run_boom_buf = self.al.load_wav('run_boom', rboom_p, force_mono=False)
                self.al_run_boom_src = self.al.create_source(self.al_run_boom_buf, looping=False, ref_dist=1.0, rolloff=0.0)
                self.al_run_boom_src.set_relative(True)
                self.al_run_boom_src.set_position((0.0, 0.0, 0.0))
                self.al_run_boom_src.set_max_gain(2.0)
            rvoice_p = horror_dir / 'run_voice.wav'
            if rvoice_p.exists():
                self.al_run_voice_buf = self.al.load_wav('run_voice', rvoice_p, force_mono=False)
                self.al_run_voice_src = self.al.create_source(self.al_run_voice_buf, looping=False, ref_dist=1.0, rolloff=0.0)
                self.al_run_voice_src.set_relative(True)
                self.al_run_voice_src.set_position((0.0, 0.0, 0.0))
                self.al_run_voice_src.set_max_gain(2.0)

            # Sarah's whispered scared encounter voice lines (head-relative stereo, intimate close presence)
            self.al_sarah_src = self.al.create_source(looping=False, ref_dist=1.0, rolloff=0.0)
            self.al_sarah_src.set_relative(True)
            self.al_sarah_src.set_position((0.0, 0.0, 0.0))
            self.al_sarah_src.set_max_gain(1.8)
            for vkey in ('oh_shit', 'fuck', 'what', 'kidding', 'what_is_that'):
                vp = voices_dir / f'sarah_{vkey}.wav'
                if vp.exists():
                    self.al_sarah_bufs[vkey] = self.al.load_wav(f'sarah_{vkey}', vp, force_mono=False)

            # Head-relative found UI foley + full-spectrum stereo TAIGA boot slam
            self.al_ui_src = self.al.create_source(looping=False, ref_dist=1.0, rolloff=0.0)
            self.al_ui_src.set_relative(True)
            self.al_ui_src.set_position((0.0, 0.0, 0.0))
            for kname in ('hover', 'click', 'toggle'):
                p = foley_dir / f'ui_{kname}.wav'
                if p.exists():
                    self.al_ui[kname] = self.al.load_wav(f'ui_{kname}', p, force_mono=False)

            boom_p = foley_dir / 'title_boom.wav'
            if boom_p.exists():
                self.al_boom_buf = self.al.load_wav('title_boom', boom_p, force_mono=False)
                self.al_boom_src = self.al.create_source(self.al_boom_buf, looping=False, ref_dist=1.0, rolloff=0.0)
                self.al_boom_src.set_relative(True)
                self.al_boom_src.set_position((0.0, 0.0, 0.0))
                self.al_boom_src.set_max_gain(2.0)

            self.al_event_ice = self.al.create_source(looping=False, ref_dist=14.0, rolloff=0.85, max_dist=260.0)
            self.al_event_forest = self.al.create_source(looping=False, ref_dist=6.0, rolloff=1.05, max_dist=65.0)

            for s in (self.al_air_up, self.al_air_back, self.al_powder, self.al_gust, self.al_pine_a, self.al_pine_b, self.al_rain, self.al_rain_roof, self.al_aurora):
                s.play()
            for opt_s in (self.al_rain_horror, self.al_rain_far, self.al_rain_reflect, self.al_aurora_hollow, self.al_void, self.al_radio):
                if opt_s is not None:
                    opt_s.play()

            self.al_steps = [self.al.load_wav(f'step{k:02}', foley_dir / f'step{k:02}.wav') for k in range(24)]
            self.al_soft = [self.al.load_wav(f'soft{k:02}', foley_dir / f'soft{k:02}.wav') for k in range(18)]
            self.al_dense = [self.al.load_wav(f'dense{k:02}', foley_dir / f'dense{k:02}.wav') for k in range(16)]
            self.al_wet = [self.al.load_wav(f'wetstep{k}', foley_dir / f'wetstep{k}.wav') for k in range(8)]
            self.al_squeak = [self.al.load_wav(f'squeak{k:02}', foley_dir / f'squeak{k:02}.wav') for k in range(16)]
            self.al_ice = [self.al.load_wav(f'icestep{k:02}', foley_dir / f'icestep{k:02}.wav') for k in range(16)]
            self.al_wood = [self.al.load_wav(f'woodstep{k:02}', foley_dir / f'woodstep{k:02}.wav') for k in range(16)]
            self.al_jump_push = [self.al.load_wav(f'jump_push{k}', foley_dir / f'jump_push{k}.wav') for k in range(3) if (foley_dir / f'jump_push{k}.wav').exists()]
            for surf in ('snow', 'ice', 'wood'):
                self.al_land[surf] = [self.al.load_wav(f'land_{surf}{k}', foley_dir / f'land_{surf}{k}.wav') for k in range(4) if (foley_dir / f'land_{surf}{k}.wav').exists()]
            self.al_ice_crack = [self.al.load_wav(f'ice_crack{k}', foley_dir / f'ice_crack{k}.wav') for k in range(4) if (foley_dir / f'ice_crack{k}.wav').exists()]
            self.al_slough = [self.al.load_wav(f'slough{k}', foley_dir / f'slough{k}.wav') for k in range(8) if (foley_dir / f'slough{k}.wav').exists()]
            self.al_droplets = [self.al.load_wav(f'droplet{k:02}', foley_dir / f'droplet{k:02}.wav') for k in range(12) if (foley_dir / f'droplet{k:02}.wav').exists()]
            self.step_pool = [self.al.create_source(looping=False, ref_dist=1.8, rolloff=0.75, max_dist=18.0) for _ in range(12)]
            self.drop_pool = [self.al.create_source(looping=False, ref_dist=1.4, rolloff=1.25, max_dist=18.0) for _ in range(6)]

        # Pygame mixer: optional piano music + boot boom + fallback when OpenAL is unavailable
        self.piano_enabled = False
        self.piano_starts = 0
        self.next_piano = 6.0
        self.piano_elapsed = 0.0
        self.pg_fallback = self.enabled and not self.al.enabled
        if self.enabled:
            pygame.mixer.set_num_channels(max(CHANNEL_COUNT, pygame.mixer.get_num_channels()))
            pygame.mixer.music.load(str(music_dir / 'piano.ogg'))
            pygame.mixer.music.set_volume(0.0)
            bp = foley_dir / 'title_boom.wav'
            if bp.exists():
                self.pg_boom = pygame.mixer.Sound(str(bp))
            if (horror_dir / 'run_boom.wav').exists():
                self.pg_run_boom = pygame.mixer.Sound(str(horror_dir / 'run_boom.wav'))
            if (horror_dir / 'run_voice.wav').exists():
                self.pg_run_voice = pygame.mixer.Sound(str(horror_dir / 'run_voice.wav'))
            for vkey in ('oh_shit', 'fuck', 'what', 'kidding', 'what_is_that'):
                vp = voices_dir / f'sarah_{vkey}.wav'
                if vp.exists():
                    self.pg_sarah[vkey] = pygame.mixer.Sound(str(vp))
            if self.pg_fallback:
                self.pg_steps = [pygame.mixer.Sound(str(foley_dir / f'step{k:02}.wav')) for k in range(24)]
                self.pg_squeak = [pygame.mixer.Sound(str(foley_dir / f'squeak{k:02}.wav')) for k in range(16)]
                self.pg_ice = [pygame.mixer.Sound(str(foley_dir / f'icestep{k:02}.wav')) for k in range(16)]
                self.pg_wood = [pygame.mixer.Sound(str(foley_dir / f'woodstep{k:02}.wav')) for k in range(16)]
                for kname in ('hover', 'click', 'toggle'):
                    p = foley_dir / f'ui_{kname}.wav'
                    if p.exists():
                        self.pg_ui[kname] = pygame.mixer.Sound(str(p))

    def play_ui(self, kind: str = 'click', muted: bool = False):
        """Play subtle found mechanical UI foley (hover / click / toggle)."""
        if muted or self.silent:
            return
        gains = {'hover': 0.24, 'click': 0.48, 'toggle': 0.40}
        g = gains.get(kind, 0.40)
        if self.al.enabled and self.al_ui_src is not None and kind in self.al_ui:
            self.al_ui_src.stop()
            self.al_ui_src.set_buffer(self.al_ui[kind])
            self.al_ui_src.set_gain(g)
            self.al_ui_src.set_pitch(self.rng.uniform(0.96, 1.04))
            self.al_ui_src.play()
        elif self.pg_fallback and kind in self.pg_ui:
            lvl = max(0.08, self.master) * g * 0.55
            play_at(pygame.mixer.Channel(2), self.pg_ui[kind], lvl, lvl)

    def play_title_boom(self, muted: bool = False, master: float = 0.75):
        """Play unmistakable loud full-spectrum stereo glacial impact for the TAIGA intro slam."""
        if muted or self.silent:
            return
        if self.enabled and self.pg_boom is not None:
            lvl = max(0.35, min(1.0, master * 1.12))
            play_at(pygame.mixer.Channel(1), self.pg_boom, lvl, lvl)
        elif self.al.enabled and self.al_boom_src is not None:
            self.al_boom_src.stop()
            self.al_boom_src.set_gain(1.35)
            self.al_boom_src.set_pitch(1.0)
            self.al_boom_src.play()

    def play_run_event(self, muted: bool = False, master: float = 0.75):
        """Play the headphone-safe deep 43-54 Hz sub-bass Run boom layered with the full 8.39s woman's warning."""
        self.run_events_played += 1
        if muted or self.silent:
            return
        if self.al.enabled:
            if self.al_run_boom_src is not None:
                self.al_run_boom_src.stop()
                self.al_run_boom_src.set_gain(1.38)
                self.al_run_boom_src.set_pitch(1.0)
                self.al_run_boom_src.play()
            if self.al_run_voice_src is not None:
                self.al_run_voice_src.stop()
                self.al_run_voice_src.set_gain(1.18)
                self.al_run_voice_src.set_pitch(1.0)
                self.al_run_voice_src.play()
        elif self.enabled:
            lvl = max(0.30, min(1.0, master * 1.05))
            if self.pg_run_boom is not None:
                play_at(pygame.mixer.Channel(6), self.pg_run_boom, lvl, lvl)
            if self.pg_run_voice is not None:
                play_at(pygame.mixer.Channel(7), self.pg_run_voice, lvl * 0.92, lvl * 0.92)

    def play_sarah_voice(self, key: str, muted: bool = False, active: bool = True) -> bool:
        """Play one of Sarah's whispered scared encounter lines (never interrupts an active line)."""
        if muted or not active:
            return False
        if self.silent:
            self.sarah_voice_count += 1
            return True
        if self.al.enabled and self.al_sarah_src is not None and key in self.al_sarah_bufs:
            if self.al_sarah_src.is_playing():
                return False
            self.al_sarah_src.set_buffer(self.al_sarah_bufs[key])
            self.al_sarah_src.set_gain(1.08)
            self.al_sarah_src.set_pitch(1.0)
            self.al_sarah_src.play()
            self.sarah_voice_count += 1
            return True
        if self.pg_fallback and key in self.pg_sarah:
            ch = pygame.mixer.Channel(8)
            if ch.get_busy():
                return False
            lvl = max(0.20, min(1.0, self.master * 1.05))
            play_at(ch, self.pg_sarah[key], lvl, lvl)
            self.sarah_voice_count += 1
            return True
        return False

    def breath_cue(self, kind: str, exertion: float = 0.0, fast: bool = False, muted: bool = False, active: bool = True):
        """Trigger natural unmasked outdoor human breathing (WSOLA pitch-preserved fast bank in Dark Mode panic!)."""
        if muted or not active or self.silent or not self.al.enabled or self.al_breath_src is None:
            return
        if fast:
            bank = (self.al_breath_fast_in if kind == 'in' else self.al_breath_fast_out) or (
                self.al_breath_in if kind == 'in' else self.al_breath_out
            )
        else:
            bank = self.al_breath_in if kind == 'in' else self.al_breath_out
        if not bank:
            return
        ex = max(0.0, min(1.0, float(exertion)))
        # Quieter, natural unmasked breath presence (never sounds loud or through a mask!)
        base_g = (0.20 if kind == 'in' else 0.28) + ex * (0.12 if kind == 'in' else 0.16)
        if fast:
            base_g += 0.06
        # Strictly natural 1.0x pitch (0.985..1.015) — NEVER shifts pitch up like a chipmunk!
        pitch = self.rng.uniform(0.985, 1.015)
        self.al_breath_src.stop()
        self.al_breath_src.set_buffer(self.rng.choice(bank))
        self.al_breath_src.set_gain(base_g)
        self.al_breath_src.set_pitch(pitch)
        self.al_breath_src.play()
        self.breath_count += 1
        if fast:
            self.fast_breath_count += 1

    def _play_step_al(self, buf_id: int, pos, gain: float, pitch: float = 1.0):
        if not self.al.enabled or gain <= 0.002:
            return
        src = self.step_pool[self.step_pool_idx]
        self.step_pool_idx = (self.step_pool_idx + 1) % len(self.step_pool)
        src.stop()
        src.set_buffer(buf_id)
        src.set_position(pos)
        src.set_gain(gain)
        src.set_pitch(pitch)
        src.play()

    def jump(self, pos, surface: str = 'snow', muted: bool = False, active: bool = True):
        if muted or not active or self.silent:
            return
        self.jump_count += 1
        boot_pos = np.asarray(pos, dtype=float) + np.array([0.0, -1.55, 0.0])
        if self.al.enabled:
            bank = self.al_ice if surface == 'ice' else (self.al_wood if surface == 'wood' else self.al_jump_push)
            if bank:
                self._play_step_al(self.rng.choice(bank), boot_pos, 0.58, self.rng.uniform(1.04, 1.14))

    def land(self, pos, impact_speed: float, surface: str = 'snow', rain: float = 0.0, muted: bool = False, active: bool = True):
        if muted or not active or self.silent:
            return
        self.step_duck = 1.0
        boot_pos = np.asarray(pos, dtype=float) + np.array([0.0, -1.58, 0.0])
        strength = max(0.45, min(1.15, abs(impact_speed) / 5.5))
        if self.al.enabled:
            bank = self.al_land.get(surface) or self.al_land['snow']
            if bank:
                self._play_step_al(self.rng.choice(bank), boot_pos, 0.82 * strength, self.rng.uniform(0.94, 1.04))
            if rain > 0.12 and surface == 'snow' and self.al_wet:
                self._play_step_al(self.rng.choice(self.al_wet), boot_pos, 0.48 * rain * strength, self.rng.uniform(0.92, 1.04))

    def play_phantom_step(self, world_pos, muted: bool = False, active: bool = True):
        if muted or not active or self.silent or not self.al.enabled or not self.al_steps:
            return
        self._play_step_al(self.rng.choice(self.al_steps), world_pos, 0.52, self.rng.uniform(0.90, 0.98))

    def play_horror_swell(self, world_pos, muted: bool = False, active: bool = True, env_gain: float = 0.8):
        if muted or not active or self.silent or not self.al.enabled or not self.al_horror_swell or self.al_event_horror is None:
            return
        if self.al_event_horror.is_playing():
            return
        self.al_event_horror.set_buffer(self.rng.choice(self.al_horror_swell))
        self.al_event_horror.set_position(world_pos)
        self.al_event_horror.set_gain(0.40 * env_gain)
        self.al_event_horror.set_pitch(self.rng.uniform(0.90, 1.08))
        self.al_event_horror.play()

    def step(self, pos, right_vec, speed: float, softness: float = 0.5, surface: str = 'snow', cold: float = 0.5, rain: float = 0.0, muted: bool = False, active: bool = True, master: float = 0.75):
        if muted or not active:
            return
        self.foot = 1 - self.foot
        self.count += 1
        self.step_duck = 1.0

        side = 0.16 if self.foot else -0.16
        boot_pos = np.asarray(pos, dtype=float) + np.asarray(right_vec, dtype=float) * side + np.array([0.0, -1.55, 0.0])
        base_gain = 0.88 * (0.48 + min(speed, 2.8) * 0.075)
        pitch = self.rng.uniform(0.95, 1.05)

        if self.al.enabled:
            if surface == 'ice':
                lake_r = math.hypot(float(pos[0]), float(pos[2]))
                deep_factor = max(0.0, min(1.0, 1.0 - lake_r / 205.0))
                ice_pitch = pitch * (1.0 - 0.14 * deep_factor)
                self._play_step_al(self.rng.choice(self.al_ice), boot_pos, base_gain * (0.92 + 0.12 * deep_factor), ice_pitch)
                return
            if surface == 'wood':
                self._play_step_al(self.rng.choice(self.al_wood), boot_pos, base_gain * 0.95, pitch)
                return

            k = self.rng.randrange(len(self.al_steps))
            while k == self.last_step:
                k = self.rng.randrange(len(self.al_steps))
            self.last_step = k
            softness = max(0.08, min(0.95, softness + self.rng.uniform(-0.12, 0.12)))
            w = np.array([(1 - softness) ** 1.6, softness ** 1.25, 1.6 * softness * (1 - softness)])
            w /= w.sum()
            dry_scale = 1.0 - rain * 0.65
            self._play_step_al(self.al_steps[k], boot_pos, base_gain * float(w[0]) * dry_scale, pitch)
            self._play_step_al(self.rng.choice(self.al_soft), boot_pos, base_gain * float(w[1]) * 1.25 * dry_scale, pitch)
            self.soft_count += int(softness > 0.55)
            kd = self.rng.randrange(len(self.al_dense))
            while kd == self.last_dense:
                kd = self.rng.randrange(len(self.al_dense))
            self.last_dense = kd
            self._play_step_al(self.al_dense[kd], boot_pos, base_gain * float(w[2]) * 1.05 * dry_scale, pitch)
            self.dense_count += 1
            if cold * (1.0 - rain) > 0.15:
                sq_gain = base_gain * cold * (1.0 - rain) * 0.58
                self._play_step_al(self.rng.choice(self.al_squeak), boot_pos, sq_gain, self.rng.uniform(0.94, 1.06))
            if rain > 0.05:
                self._play_step_al(self.rng.choice(self.al_wet), boot_pos, base_gain * rain * 0.68, pitch)
        elif self.pg_fallback:
            g = master * OUTPUT_GAIN * base_gain * 0.65
            bank = self.pg_ice if surface == 'ice' else (self.pg_wood if surface == 'wood' else self.pg_steps)
            play_at(pygame.mixer.Channel(3 + self.foot), self.rng.choice(bank), g, g)

    def play_creature(self, biome_id: int, world_pos, muted: bool = False, active: bool = True, env_gain: float = 0.85):
        if muted or not active or self.silent or not self.al.enabled or self.al_event_creature is None:
            return
        if self.al_event_creature.is_playing():
            return
        buf = 0
        if biome_id == 0 and self.al_creature_chatter:
            buf = self.rng.choice(self.al_creature_chatter)
        elif biome_id == 1 and self.al_creature_cosmic:
            buf = self.al_creature_cosmic
        elif biome_id == 2 and self.al_creature_growl:
            buf = self.al_creature_growl
        else:
            pool = list(self.al_creature_chatter) + ([self.al_creature_growl] if self.al_creature_growl else [])
            if pool:
                buf = self.rng.choice(pool)
        if not buf:
            return
        self.al_event_creature.set_buffer(buf)
        self.al_event_creature.set_position(world_pos)
        self.al_event_creature.set_gain(0.76 * max(0.65, env_gain))
        self.al_event_creature.set_pitch(self.rng.uniform(0.94, 1.05))
        self.al_event_creature.play()

    def update_roamers(self, roamers, player_pos, dark_mode: bool, active: bool, muted: bool):
        """Drive per-roamer 3D spatial forward mumbling (normal) & backward mumbling (Dark Mode)."""
        if not self.al.enabled or not self.al_roamer_srcs:
            return
        if muted or not active or not roamers:
            for src in self.al_roamer_srcs:
                if src.is_playing():
                    src.stop()
            return

        # Instant transition when entering or leaving Dark Mode so forward mumble never lingers in Dark Mode
        if dark_mode != self.roamer_was_dark:
            self.roamer_was_dark = dark_mode
            for idx, src in enumerate(self.al_roamer_srcs):
                src.stop()
                # Stagger start times across all 8 dwellers so an eerie chorus of backward mumbling swells from all directions!
                self.roamer_next_mumble[idx] = self.age + (0.20 + idx * 0.62 if dark_mode else self.rng.uniform(4.0, 12.0))

        p = np.asarray(player_pos, dtype=float)
        bank = self.al_creature_mumble_rev if dark_mode else self.al_creature_mumble
        if not bank:
            return

        for idx, src in enumerate(self.al_roamer_srcs):
            if idx >= len(roamers):
                if src.is_playing():
                    src.stop()
                continue
            rm = roamers[idx]
            head_y = 2.05 if getattr(rm, 'archetype', '') == 'scissors' else 1.55
            head_pos = (float(rm.pos[0]), float(rm.pos[1]) + head_y, float(rm.pos[2]))
            dist = math.hypot(float(rm.pos[0]) - float(p[0]), float(rm.pos[2]) - float(p[2]))
            src.set_position(head_pos)

            if dark_mode:
                # ALL converging/staring dwellers across the map emit staggered 3D backward mumbling!
                prox_boost = 1.0 + max(0.0, 1.0 - dist / 16.0) * 0.40
                src.set_gain(min(1.18, 0.68 * prox_boost))
                if not src.is_playing() and self.age >= self.roamer_next_mumble[idx] and dist < 88.0:
                    src.set_buffer(self.rng.choice(bank))
                    # Slightly deeper sinister pitch for the towering Scissor creature!
                    p_lo, p_hi = (0.76, 0.88) if getattr(rm, 'archetype', '') == 'scissors' else (0.84, 1.04)
                    src.set_pitch(self.rng.uniform(p_lo, p_hi))
                    src.play()
                    self.mumble_rev_count += 1
                    self.roamer_next_mumble[idx] = self.age + self.rng.uniform(0.55, 2.5)
            else:
                # Normal wandering: quiet uncanny forward muttering when near any roaming figure
                if dist < 34.0:
                    src.set_gain(0.48)
                    if not src.is_playing() and self.age >= self.roamer_next_mumble[idx]:
                        src.set_buffer(self.rng.choice(bank))
                        p_lo, p_hi = (0.78, 0.88) if getattr(rm, 'archetype', '') == 'scissors' else (0.86, 0.98)
                        src.set_pitch(self.rng.uniform(p_lo, p_hi))
                        src.play()
                        self.mumble_count += 1
                        self.roamer_next_mumble[idx] = self.age + self.rng.uniform(8.0, 18.0)
                else:
                    if src.is_playing():
                        src.stop()

    def reset_biome(self):
        if self.al.enabled:
            for src in (self.al_event_ice, self.al_event_forest, self.al_event_horror, self.al_event_creature, self.al_run_boom_src, self.al_run_voice_src, self.al_sarah_src):
                if src is not None:
                    src.stop()
            for src in self.al_roamer_srcs:
                src.stop()
            self.roamer_was_dark = False
            for s_rt in self.al_redtree:
                s_rt.set_gain(0.0)
                s_rt.stop()
            self.redtree_active_idx = -1
            if self.al_radio is not None:
                self.al_radio.set_gain(0.0)

    def pause(self, paused: bool):
        self.al.pause_all(paused)
        if self.enabled:
            if paused:
                pygame.mixer.pause()
                pygame.mixer.music.pause()
            else:
                pygame.mixer.unpause()
                pygame.mixer.music.unpause()

    def update(
        self, dt, t, pos, basis, vel_xz, speed, biome_id, gust, wind,
        rain, canopy, shelter, master, wind_gain, music_gain, env_gain,
        active, muted, quiet_snow=0.0, ice_fog=0.0, snow_cold=0.5, nearest_trees=None,
        aurora=0.0, overcast=0.0, monolith_pos=None, monolith_strength=0.0,
        red_tree_dark=0.0, red_tree_track=0, red_tree_near=0.0,
        roamers=None, dark_mode_converge=False,
    ):
        self.step_duck = max(0.0, self.step_duck - dt / 0.30)
        fade = min(1.0, t / 1.8) * (0.0 if (muted or not active) else master * OUTPUT_GAIN)
        self.master = fade
        self.mute = fade <= 0.0
        self.rain = rain
        if active:
            self.age += dt
            self.piano_elapsed += dt

        if self.enabled:
            if muted or not active:
                pygame.mixer.Channel(1).set_volume(0.0)
            if self.piano_enabled and active and not muted:
                if not pygame.mixer.music.get_busy() and self.piano_elapsed >= self.next_piano:
                    pygame.mixer.music.play(fade_ms=4000)
                    self.piano_starts += 1
                    self.next_piano = self.piano_elapsed + 104.0 + self.rng.uniform(25.0, 45.0)
            pygame.mixer.music.set_volume(
                (0.19 - gust * 0.06) * (1.0 - self.step_duck * 0.12) * fade * music_gain * (1.0 if self.piano_enabled else 0.0)
            )

        if not self.al.enabled:
            return

        forward = basis[:, 2]
        up = basis[:, 1]
        vel3 = (float(vel_xz[0]), 0.0, float(vel_xz[1]))
        self.al.set_listener(pos, forward, up, vel3, master_gain=fade)

        wmag = math.hypot(float(wind[0]), float(wind[1]))
        wdir = np.array([float(wind[0]) / wmag, 0.0, float(wind[1]) / wmag]) if wmag > 0.05 else np.array([0.8, 0.0, 0.6])
        wperp = np.array([-wdir[2], 0.0, wdir[0]])

        p = np.asarray(pos, dtype=float)
        rt_near = max(0.0, min(1.0, float(red_tree_near)))
        rtd = max(0.0, min(1.0, float(red_tree_dark)))
        # Standing beneath the Red Tree or entering Cold Rain trims generic wind so the rich rain/space audio shines!
        hush = (1.0 - quiet_snow * 0.48) * (1.0 - rt_near * 0.42) * (1.0 - rain * 0.45)
        duck = 1.0 - self.step_duck * 0.20

        # 1. Directional Upwind Air & Snowstorm Powder
        self.al_air_up.set_position(p - wdir * 4.5 + np.array([0.0, 0.35, 0.0]))
        self.al_air_back.set_position(p + wdir * 8.0 + np.array([0.0, 0.2, 0.0]))
        self.al_powder.set_position(p - wdir * 3.2 + np.array([0.0, -0.35, 0.0]))

        air_lvl = (0.14 + gust * 0.42) * (1.0 - shelter * 0.72) * (1.0 - ice_fog * 0.14) * hush * duck * wind_gain
        pow_lvl = (0.02 + gust * gust * 0.36) * (1.0 - shelter * 0.88) * (1.0 - rain * 0.88) * hush * duck * wind_gain
        self.al_air_up.set_gain(air_lvl * 0.82)
        self.al_air_back.set_gain(air_lvl * 0.28)
        self.al_powder.set_gain(pow_lvl)

        # 2. Moving 3D Wind-Gust Sweep Front
        if active and gust > 0.14 and quiet_snow < 0.7:
            if self.gust_cooldown > 0.0:
                self.gust_cooldown -= dt
                self.al_gust.set_gain(0.0)
            else:
                self.gust_active_t += dt
                frac = self.gust_active_t / self.gust_duration
                if frac >= 1.0:
                    self.gust_active_t = 0.0
                    self.gust_side = self.rng.choice((-1.0, 1.0))
                    self.gust_offset = self.rng.uniform(3.5, 9.0)
                    self.gust_duration = self.rng.uniform(4.5, 8.5) / (0.65 + gust * 0.75)
                    self.gust_cooldown = self.rng.uniform(1.5, 6.0) * (1.15 - gust * 0.85)
                    self.al_gust.set_gain(0.0)
                else:
                    along = -28.0 + 56.0 * frac
                    gpos = p + wdir * along + wperp * (self.gust_side * self.gust_offset) + np.array([0.0, 0.8, 0.0])
                    self.al_gust.set_position(gpos)
                    env = math.sin(math.pi * frac) ** 1.4
                    self.al_gust.set_gain((0.12 + gust * 0.48) * env * (1.0 - shelter * 0.78) * (1.0 - rain * 0.45) * wind_gain)
                    self.al_gust.set_pitch(0.88 + gust * 0.26)
        else:
            self.al_gust.set_gain(0.0)

        # 3. 3D Positioned Nearby Spruce/Pine Grove Canopy Rustle
        trees = nearest_trees or []
        pine_base = (0.06 + gust * 0.42) * (1.0 - quiet_snow * 0.55) * (1.0 - rain * 0.35) * env_gain
        for idx, src in enumerate((self.al_pine_a, self.al_pine_b)):
            if idx < len(trees):
                tx, ty, tz, tdist = trees[idx]
                src.set_position((tx, ty, tz))
                prox = max(0.0, min(1.0, 1.0 - tdist / 42.0))
                src.set_gain(pine_base * (0.25 + 0.75 * prox))
            else:
                src.set_gain(0.0)

        # 4. FULL-RANGE UNMODIFIED Cold Rain + Dark Forest Horror Ambience!
        # Head-relative stereo plays the entire 152.8s track completely untouched (full 20Hz-20kHz, full dynamic range).
        in_cabin = (biome_id == 3) and (shelter > 0.35)
        if self.al_rain_horror is not None:
            # Gentle shelter attenuation inside cabin only; NEVER oscillated, NEVER enveloped, NEVER limited!
            rt_rain_keep = 1.0 - rtd * 0.42
            rain_horror_gain = 1.25 * rain * (1.0 - shelter * 0.26) * rt_rain_keep
            self.al_rain_horror.set_gain(rain_horror_gain)
            # Keep legacy foreground drizzle & cabin roof subtle so they complement without ever masking rain_horror!
            self.al_rain.set_position(p - wdir * 2.2 + np.array([0.0, 2.8, 0.0]))
            self.al_rain.set_gain(0.24 * rain * (1.0 - shelter * 0.72) * env_gain)
            if self.al_rain_far is not None:
                self.al_rain_far.set_gain(0.0)
            if self.al_rain_reflect is not None:
                self.al_rain_reflect.set_gain(0.0)
        else:
            squall_wave = 0.68 + 0.32 * math.sin(t * 0.21 + float(p[0]) * 0.025) * math.cos(t * 0.13 - float(p[2]) * 0.02)
            self.al_rain.set_position(p - wdir * 2.2 + np.array([0.0, 2.8, 0.0]))
            self.al_rain.set_gain(0.74 * rain * squall_wave * (1.0 - shelter * 0.68) * env_gain)
            if self.al_rain_far is not None:
                self.al_rain_far.set_position(p - wdir * 12.0 + np.array([0.0, 4.5, 0.0]))
                self.al_rain_far.set_gain(0.58 * rain * (1.0 - shelter * 0.48) * env_gain)
            if self.al_rain_reflect is not None:
                refl_env = 0.28 if biome_id == 1 else (0.72 if biome_id == 2 else 0.85)
                self.al_rain_reflect.set_position(p + wdir * 4.5 + np.array([0.0, 1.4, 0.0]))
                self.al_rain_reflect.set_gain(0.46 * rain * refl_env * (1.0 - shelter * 0.55) * env_gain)

        self.al_rain_roof.set_position((0.0, float(p[1]) + 2.4, 0.4) if biome_id == 3 else (float(p[0]), float(p[1]) + 4.0, float(p[2])))
        roof_gain = (0.52 * shelter if in_cabin else (0.20 * max(0.0, 1.0 - math.hypot(float(p[0]), float(p[2])) / 16.0) if biome_id == 3 else 0.0))
        self.al_rain_roof.set_gain(roof_gain * rain * env_gain)

        # 5. Overhead Aurora Borealis
        look_up = max(0.0, float(basis[1, 2]))
        aurora_vis = max(0.0, float(aurora)) * (1.0 - float(overcast) * 0.85)
        if aurora_vis > 0.25 and active:
            self.aurora_time = min(24.0, self.aurora_time + dt)
        else:
            self.aurora_time = max(0.0, self.aurora_time - dt * 1.5)
        hollow_swell = min(1.0, self.aurora_time / 10.0) ** 1.25
        self.al_aurora.set_position(p + np.array([math.sin(t * 0.05) * 8.0, 14.0, 9.0]))
        aurora_breathe = 0.80 + 0.20 * math.sin(t * 0.19)
        self.al_aurora.set_gain(0.14 * aurora_vis * aurora_breathe * (0.78 + 0.42 * look_up) * (1.0 - rtd * 0.90) * env_gain)
        if self.al_aurora_hollow is not None:
            self.al_aurora_hollow.set_gain(0.42 * aurora_vis * hollow_swell * (0.82 + 0.26 * look_up) * (1.0 - rtd * 0.92) * max(0.55, env_gain))

        # 5b. Subtle 3D Horror Void Sub-Drone
        if self.al_void is not None:
            if monolith_pos is not None and monolith_strength > 0.02:
                mv = np.asarray(monolith_pos, dtype=float) - p
                md = max(1.0, float(np.linalg.norm(mv)))
                facing = max(0.0, float(np.dot(mv / md, forward)))
                self.al_void.set_position(p + (mv / md) * 26.0)
                self.al_void.set_gain(0.24 * float(monolith_strength) * (0.35 + 0.65 * facing) * env_gain)
            elif biome_id == 1 and ice_fog > 0.25:
                self.al_void.set_position((0.0, LAKE_LEVEL + 1.0, 0.0))
                self.al_void.set_gain(0.14 * float(ice_fog) * env_gain)
            else:
                self.al_void.set_gain(0.0)

        # 5c. Timber Outpost Unreliable Brass Field Radio
        if self.al_radio is not None:
            if biome_id == 3:
                rp = radio_world_pos(3)
                rdist = float(np.linalg.norm(np.asarray(rp, dtype=float) - p))
                prox_radio = max(0.0, 1.0 - max(0.0, rdist - 1.5) / 12.0) ** 1.65
                if prox_radio > 0.002:
                    self.al_radio.set_position(rp)
                    night_boost = 0.62 + 0.48 * min(1.0, aurora + ice_fog * 0.5)
                    self.al_radio.set_gain(0.28 * night_boost * prox_radio * env_gain * (1.0 - rtd * 0.78))
                else:
                    self.al_radio.set_gain(0.0)
            else:
                self.al_radio.set_gain(0.0)

        # 5d. Red Tree Space-Horror Track (EXACTLY ONE of the two tracks, full-range, UN-LIMITED & UN-ENVELOPED!)
        # Bleeds in smoothly as you walk close to the Red Tree, and commands the full soundstage in Dark Mode!
        if self.al_redtree:
            sel = int(red_tree_track) % len(self.al_redtree)
            # Presence driven by EITHER walking close to the Red Tree OR staring/Dark Mode!
            rt_drive = max(rtd, rt_near * 0.58)
            for idx, s_rt in enumerate(self.al_redtree):
                if idx == sel and rt_drive > 0.005:
                    target_g = 1.32 * rt_drive * max(0.85, env_gain)
                    if not s_rt.is_playing():
                        s_rt.play()
                    s_rt.set_gain(target_g)
                else:
                    s_rt.set_gain(0.0)
                    if s_rt.is_playing():
                        s_rt.stop()
            self.redtree_active_idx = sel if rt_drive > 0.005 else -1
            if rtd > 0.05:
                # Eerie vacuum hush on normal outdoor wind while the space horror track takes over
                hush_rt = 1.0 - rtd * 0.74
                self.al_air_up.set_gain(air_lvl * 0.82 * hush_rt)
                self.al_air_back.set_gain(air_lvl * 0.28 * hush_rt)
                self.al_powder.set_gain(pow_lvl * hush_rt)

        # 5e. Per-roamer 3D spatial mumbling (forward when roaming, BACKWARD when converging/staring in Dark Mode!)
        self.update_roamers(roamers, pos, dark_mode=bool(dark_mode_converge), active=active, muted=muted)

        if self.mute:
            return

        # 6. 3D Spatial Rain Droplets
        if rain > 0.08 and self.al_droplets and self.age >= self.next_droplet:
            src = self.drop_pool[self.drop_pool_idx]
            self.drop_pool_idx = (self.drop_pool_idx + 1) % len(self.drop_pool)
            src.stop()
            src.set_buffer(self.rng.choice(self.al_droplets))
            if biome_id == 3 and math.hypot(float(p[0]), float(p[2])) < 15.0:
                dpos = (self.rng.uniform(-4.8, 4.8), float(p[1]) - 0.6 + self.rng.uniform(0.0, 1.6), 5.8 + self.rng.uniform(-0.35, 0.35))
                dgain = 0.44 * rain * env_gain
            elif trees and self.rng.random() < 0.65:
                tx, ty, tz, _ = self.rng.choice(trees)
                dpos = (tx + self.rng.uniform(-2.0, 2.0), max(0.2, float(p[1]) + self.rng.uniform(-1.0, 1.8)), tz + self.rng.uniform(-2.0, 2.0))
                dgain = 0.34 * rain * env_gain
            else:
                ang = self.rng.uniform(0.0, math.tau)
                r = self.rng.uniform(1.3, 5.5)
                dpos = (float(p[0]) + math.cos(ang) * r, float(p[1]) - 1.3 + self.rng.uniform(0.0, 0.7), float(p[2]) + math.sin(ang) * r)
                dgain = 0.28 * rain * (1.0 - shelter * 0.55) * env_gain
            src.set_position(dpos)
            src.set_gain(dgain)
            src.set_pitch(self.rng.uniform(0.84, 1.20))
            src.play()
            self.droplet_events += 1
            self.next_droplet = self.age + self.rng.uniform(0.14, 0.46) / max(0.25, rain)

        # 7. Real Frozen Lake Thermal Ice Fractures
        if biome_id == 1 and self.al_ice_crack:
            lake_dist = math.hypot(float(p[0]), float(p[2]))
            lake_prox = max(0.0, min(1.0, 1.35 - lake_dist / 340.0))
            if lake_prox > 0.1 and self.age >= self.next_ice_crack and not self.al_event_ice.is_playing():
                ang = self.rng.uniform(0.0, math.tau)
                r = self.rng.uniform(18.0, 75.0)
                ix = max(-180.0, min(180.0, float(p[0]) + math.cos(ang) * r))
                iz = max(-180.0, min(180.0, float(p[2]) + math.sin(ang) * r))
                self.al_event_ice.set_buffer(self.rng.choice(self.al_ice_crack))
                self.al_event_ice.set_position((ix, LAKE_LEVEL, iz))
                self.al_event_ice.set_gain((0.32 + 0.24 * lake_prox) * (1.0 - rain * 0.45) * env_gain)
                self.al_event_ice.set_pitch(self.rng.uniform(0.88, 1.10))
                self.al_event_ice.play()
                self.ice_events += 1
                self.next_ice_crack = self.age + self.rng.uniform(12.0, 28.0)

        # 8. Real 3D Snow & Ice Sloughing off Spruce/Pine Boughs
        if trees and self.al_slough and rain < 0.35 and self.age >= self.next_forest_cue and not self.al_event_forest.is_playing():
            tx, ty, tz, _ = self.rng.choice(trees)
            self.al_event_forest.set_buffer(self.rng.choice(self.al_slough))
            self.al_event_forest.set_position((tx, ty, tz))
            self.al_event_forest.set_gain(0.42 * env_gain)
            self.al_event_forest.set_pitch(self.rng.uniform(0.92, 1.08))
            self.al_event_forest.play()
            self.forest_events += 1
            self.next_forest_cue = self.age + self.rng.uniform(14.0, 32.0)

    def close(self):
        self.al.close()


Soundscape = WinterSoundscape
