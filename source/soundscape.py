"""3D Binaural / Stereo Winter Soundscape powered by bundled OpenAL Soft.

Full-bandwidth real-world field recordings + Zimmer / Little Nightmares heavy sub-bass philosophy:
  - Directional upwind wind, snowstorm powder hiss, sweeping 3D gusts, heavy-bass howling storm
    (505999), and haunting Timber Outpost cabin window/ridge whistling drafts (69512)
  - Nearby 3D spruce/pine grove foliage rustle + real falling snow/ice sloughs
  - Full-range 5.1->stereo Cold Rain + Dark Forest Horror ambience (609035) layered cleanly with
    freezing rain on snow-covered leaves (413854), outdoors rain-on-hood (114521), heavy timber
    roof/dock rain (810692), and 12 real field-recorded 3D water droplets (zero synthesis)
  - Real grounded 3D footsteps for both player and stalking creatures (883836 mono 3D steps)
  - Real outdoor human breathing (492147) + WSOLA pitch-preserved fast panicked breath
  - Per-roamer 3D spatial creature mumbling (forward rambling with occasional eerie pre-Dark-Mode
    reversed phrases, switching to full backward chorus in Dark Mode)
  - Cinema heavy sub-bass / 808 horror cues (stalker gaze-lock sub-drops, Red Tree brooding
    sub-bass pulse, and night Run sub-drop) with dynamic bed ducking for zero-clipping clarity
  - 10 Fish Audio Sarah protagonist dialogue lines + subtle UI foley & TAIGA boot slam
"""
from __future__ import annotations
import math
import random
import numpy as np
import pygame
from audio_mix import play_at
from biomes import LAKE_LEVEL, hearth_world_pos, radio_world_pos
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
        self.next_ice_crack = 7.5
        self.next_forest_cue = 10.0
        self.next_frost_crack = 8.5
        self.next_cabin_creak = 11.0
        self.next_droplet = 0.5
        self.ice_events = 0
        self.forest_events = 0
        self.frost_crack_events = 0
        self.cabin_creak_events = 0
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
        self.roamer_step_count = 0
        self.stalker_sub_count = 0
        self.redmode_growl_count = 0
        self.scissor_shear_count = 0
        self.teeth_chatter_count = 0
        self.monster_breath_count = 0
        self.stalker_sub_base_gain = 0.96
        self.run_boom_base_gain = 1.38
        self.step_duck = 0.0
        self.voice_duck = 0.0
        self.sub_duck = 0.0
        self.stalker_step_duck = 0.0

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
        self.al_ice_sing = []
        self.al_ice_boom = []
        self.al_slough = []
        self.al_frost_crack = []
        self.al_cabin_creak = []
        self.al_hearth_fire = None
        self.al_event_frost = None
        self.al_event_cabin = None
        self.al_droplets = []
        self.al_roamer_steps = []
        self.roamer_step_pool = []
        self.roamer_step_idx = 0
        self.al_stalker_sub = []
        self.al_stalker_sub_src = None
        self.al_redtree_sub = None
        self.al_lake_red_bed = None
        self.al_redmode_growl_buf = 0
        self.al_redmode_growl_src = None
        self.al_monster_breath_loops = []
        self.al_roamer_breath_srcs = []
        self.al_scissor_chatter_loop = None
        self.roamer_next_breath = [1.8 + i * 1.1 for i in range(8)]
        self.al_scissor_shear = []
        self.al_shear_src = None
        self.al_teeth_chatter = []
        self.al_chatter_src = None
        self.al_redtree_sink_src = None
        self.al_storm_howl = None
        self.al_window_wind = None
        self.al_rain_hood = None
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

            # Real heavy-bass howling winter storm (505999) + haunting cabin/ridge window whistle (69512)
            if (amb_dir / 'storm_howl.wav').exists():
                self.al_storm_howl = self.al.create_source(
                    self.al.load_wav('storm_howl', amb_dir / 'storm_howl.wav', force_mono=False),
                    looping=True, ref_dist=1.0, rolloff=0.0,
                )
                self.al_storm_howl.set_relative(True)
                self.al_storm_howl.set_position((0.0, 0.0, 0.0))
                self.al_storm_howl.set_max_gain(1.5)
            if (amb_dir / 'window_wind.wav').exists():
                self.al_window_wind = self.al.create_source(
                    self.al.load_wav('window_wind', amb_dir / 'window_wind.wav', force_mono=False),
                    looping=True, ref_dist=1.0, rolloff=0.0,
                )
                self.al_window_wind.set_relative(True)
                self.al_window_wind.set_position((0.0, 0.0, 0.0))
                self.al_window_wind.set_max_gain(1.4)

            # Full-range, UNMODIFIED 5.1->stereo Cold Rain + Dark Forest Horror Ambience!
            # Head-relative stereo (zero mono collapse, zero distance rolloff, zero EQ/filtering!)
            if (amb_dir / 'rain_horror.wav').exists():
                self.al_rain_horror = self.al.create_source(
                    self.al.load_wav('rain_horror', amb_dir / 'rain_horror.wav', force_mono=False),
                    looping=True, ref_dist=1.0, rolloff=0.0,
                )
                self.al_rain_horror.set_relative(True)
                self.al_rain_horror.set_position((0.0, 0.0, 0.0))
                self.al_rain_horror.set_max_gain(1.4)

            # Intimate outdoors-only rain-on-hood/jacket stereo texture (114521, fades out immediately indoors!)
            if (amb_dir / 'rain_hood.wav').exists():
                self.al_rain_hood = self.al.create_source(
                    self.al.load_wav('rain_hood', amb_dir / 'rain_hood.wav', force_mono=False),
                    looping=True, ref_dist=1.0, rolloff=0.0,
                )
                self.al_rain_hood.set_relative(True)
                self.al_rain_hood.set_position((0.0, 0.0, 0.0))

            # Real freezing rain on snow-covered leaves (413854), heavy rain on wood roof/dock (810692), & far/reflect stems
            self.al_rain = self.al.create_source(self.al.load_wav('rain', amb_dir / 'rain.wav', force_mono=True), looping=True, ref_dist=4.5, rolloff=0.45)
            self.al_rain_roof = self.al.create_source(self.al.load_wav('rain_roof', amb_dir / 'rain_roof.wav', force_mono=True), looping=True, ref_dist=3.4, rolloff=0.62)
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
            # Started on demand (not looping silently from t=0) and allowed full headroom (max_gain=1.6).
            for k in range(2):
                rtp = horror_dir / f'redtree_space{k}.wav'
                if rtp.exists():
                    s_rt = self.al.create_source(self.al.load_wav(f'redtree_space{k}', rtp, force_mono=False), looping=True, ref_dist=1.0, rolloff=0.0)
                    s_rt.set_relative(True)
                    s_rt.set_position((0.0, 0.0, 0.0))
                    s_rt.set_max_gain(1.6)
                    self.al_redtree.append(s_rt)

            # Heavy Zimmer / Little Nightmares sub-bass loops & 808 stalker gaze-lock drops!
            rtsub_p = horror_dir / 'redtree_sub_loop.wav'
            if rtsub_p.exists():
                self.al_redtree_sub = self.al.create_source(
                    self.al.load_wav('redtree_sub_loop', rtsub_p, force_mono=False),
                    looping=True, ref_dist=1.0, rolloff=0.0,
                )
                self.al_redtree_sub.set_relative(True)
                self.al_redtree_sub.set_position((0.0, 0.0, 0.0))
                self.al_redtree_sub.set_max_gain(1.5)
            # Frozen Lake Red/Dark Mode eerie ambient bed (134930 — ultra-deep 99 Hz subterranean dread!)
            lbed_p = horror_dir / 'lake_red_bed.wav'
            if lbed_p.exists():
                self.al_lake_red_bed = self.al.create_source(
                    self.al.load_wav('lake_red_bed', lbed_p, force_mono=False),
                    looping=True, ref_dist=1.0, rolloff=0.0,
                )
                self.al_lake_red_bed.set_relative(True)
                self.al_lake_red_bed.set_position((0.0, 0.0, 0.0))
                self.al_lake_red_bed.set_max_gain(1.5)
            # Probabilistic Red Mode monster growl (134931 — never played on night Run-card triggers!)
            rgrowl_p = horror_dir / 'redmode_growl.wav'
            if rgrowl_p.exists():
                self.al_redmode_growl_buf = self.al.load_wav('redmode_growl', rgrowl_p, force_mono=False)
                self.al_redmode_growl_src = self.al.create_source(self.al_redmode_growl_buf, looping=False, ref_dist=1.0, rolloff=0.0)
                self.al_redmode_growl_src.set_relative(True)
                self.al_redmode_growl_src.set_position((0.0, 0.0, 0.0))
                self.al_redmode_growl_src.set_max_gain(1.6)
            # 3D mono monster breathing (134932): 4 continuous seamless 3D loops as PRIMARY creature audio signature!
            self.al_monster_breath_loops = [
                self.al.load_wav(f'monster_breath_loop{k}', horror_dir / f'monster_breath_loop{k}.wav', force_mono=True)
                for k in range(4) if (horror_dir / f'monster_breath_loop{k}.wav').exists()
            ]
            if self.al_monster_breath_loops:
                for k in range(8):
                    bsrc = self.al.create_source(
                        self.al_monster_breath_loops[k % len(self.al_monster_breath_loops)],
                        looping=True, ref_dist=7.0, rolloff=0.58, max_dist=60.0,
                    )
                    bsrc.set_max_gain(1.6)
                    bsrc.set_gain(0.0)
                    bsrc.set_pitch(0.84 + (k % 4) * 0.055)
                    self.al_roamer_breath_srcs.append(bsrc)
            # Continuous ALWAYS-ON 3D skeletal teeth chattering loop anchored directly to the Scissor creature!
            tcl_p = horror_dir / 'teeth_chatter_loop.wav'
            if tcl_p.exists():
                self.al_scissor_chatter_loop = self.al.create_source(
                    self.al.load_wav('teeth_chatter_loop', tcl_p, force_mono=True),
                    looping=True, ref_dist=5.8, rolloff=0.66, max_dist=54.0,
                )
                self.al_scissor_chatter_loop.set_max_gain(1.6)
                self.al_scissor_chatter_loop.set_gain(0.0)
            # 3D mono Scissor Creature metallic shear snaps (140889) & skeletal teeth chattering bursts (46284)
            self.al_scissor_shear = [
                self.al.load_wav(f'scissor_shear{k}', horror_dir / f'scissor_shear{k}.wav', force_mono=True)
                for k in range(5) if (horror_dir / f'scissor_shear{k}.wav').exists()
            ]
            if self.al_scissor_shear:
                self.al_shear_src = self.al.create_source(looping=False, ref_dist=5.2, rolloff=0.68, max_dist=78.0)
                self.al_shear_src.set_max_gain(1.6)
            self.al_teeth_chatter = [
                self.al.load_wav(f'teeth_chatter{k}', horror_dir / f'teeth_chatter{k}.wav', force_mono=True)
                for k in range(5) if (horror_dir / f'teeth_chatter{k}.wav').exists()
            ]
            if self.al_teeth_chatter:
                self.al_chatter_src = self.al.create_source(looping=False, ref_dist=4.2, rolloff=0.75, max_dist=52.0)
                self.al_chatter_src.set_max_gain(1.5)
            # 3D earthy sub-rumble for Red Tree violent tremor / sinking into ground!
            self.al_redtree_sink_src = self.al.create_source(looping=False, ref_dist=12.0, rolloff=0.62, max_dist=130.0)
            self.al_redtree_sink_src.set_max_gain(1.5)
            # Timber Outpost 3D crackling hearth fire loop
            hearth_p = amb_dir / 'hearth_fire.wav'
            if hearth_p.exists():
                self.al_hearth_fire = self.al.create_source(
                    self.al.load_wav('hearth_fire', hearth_p, force_mono=True),
                    looping=True, ref_dist=2.4, rolloff=1.05, max_dist=24.0,
                )
            self.al_stalker_sub = [
                self.al.load_wav(f'stalker_sub{k}', horror_dir / f'stalker_sub{k}.wav', force_mono=False)
                for k in range(3) if (horror_dir / f'stalker_sub{k}.wav').exists()
            ]
            if self.al_stalker_sub:
                self.al_stalker_sub_src = self.al.create_source(looping=False, ref_dist=1.0, rolloff=0.0)
                self.al_stalker_sub_src.set_relative(True)
                self.al_stalker_sub_src.set_position((0.0, 0.0, 0.0))
                self.al_stalker_sub_src.set_max_gain(1.5)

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

            # Sarah's 10 protagonist reaction voice lines (head-relative stereo, intimate close presence)
            self.al_sarah_src = self.al.create_source(looping=False, ref_dist=1.0, rolloff=0.0)
            self.al_sarah_src.set_relative(True)
            self.al_sarah_src.set_position((0.0, 0.0, 0.0))
            self.al_sarah_src.set_max_gain(1.6)
            sarah_keys = (
                'oh_shit', 'fuck', 'what', 'kidding', 'what_is_that',
                'red_tree', 'what_soft', 'sees_me', 'get_away', 'im_fucked',
            )
            for vkey in sarah_keys:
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

            self.al_event_ice = self.al.create_source(looping=False, ref_dist=14.0, rolloff=0.82, max_dist=260.0)
            self.al_event_forest = self.al.create_source(looping=False, ref_dist=6.0, rolloff=1.05, max_dist=65.0)
            self.al_event_frost = self.al.create_source(looping=False, ref_dist=8.5, rolloff=0.90, max_dist=85.0)
            self.al_event_cabin = self.al.create_source(looping=False, ref_dist=2.4, rolloff=1.10, max_dist=18.0)

            for s in (self.al_air_up, self.al_air_back, self.al_powder, self.al_gust, self.al_pine_a, self.al_pine_b, self.al_rain, self.al_rain_roof, self.al_aurora):
                s.play()
            for opt_s in (
                self.al_rain_horror, self.al_rain_hood, self.al_rain_far, self.al_rain_reflect,
                self.al_storm_howl, self.al_window_wind, self.al_aurora_hollow, self.al_void,
                self.al_radio, self.al_hearth_fire,
            ):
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
            self.al_ice_crack = [self.al.load_wav(f'ice_crack{k}', foley_dir / f'ice_crack{k}.wav', force_mono=True) for k in range(4) if (foley_dir / f'ice_crack{k}.wav').exists()]
            self.al_ice_sing = [self.al.load_wav(f'ice_sing{k}', foley_dir / f'ice_sing{k}.wav', force_mono=True) for k in range(4) if (foley_dir / f'ice_sing{k}.wav').exists()]
            self.al_ice_boom = [self.al.load_wav(f'ice_boom{k}', horror_dir / f'ice_boom{k}.wav', force_mono=True) for k in range(3) if (horror_dir / f'ice_boom{k}.wav').exists()]
            self.al_slough = [self.al.load_wav(f'slough{k}', foley_dir / f'slough{k}.wav', force_mono=True) for k in range(8) if (foley_dir / f'slough{k}.wav').exists()]
            self.al_frost_crack = [self.al.load_wav(f'frost_crack{k}', foley_dir / f'frost_crack{k}.wav', force_mono=True) for k in range(6) if (foley_dir / f'frost_crack{k}.wav').exists()]
            self.al_cabin_creak = [self.al.load_wav(f'cabin_creak{k}', foley_dir / f'cabin_creak{k}.wav', force_mono=True) for k in range(4) if (foley_dir / f'cabin_creak{k}.wav').exists()]
            self.al_droplets = [self.al.load_wav(f'droplet{k:02}', foley_dir / f'droplet{k:02}.wav') for k in range(12) if (foley_dir / f'droplet{k:02}.wav').exists()]
            self.al_roamer_steps = [self.al.load_wav(f'roamer_step{k:02}', foley_dir / f'roamer_step{k:02}.wav') for k in range(12) if (foley_dir / f'roamer_step{k:02}.wav').exists()]
            self.step_pool = [self.al.create_source(looping=False, ref_dist=1.8, rolloff=0.75, max_dist=18.0) for _ in range(12)]
            self.drop_pool = [self.al.create_source(looping=False, ref_dist=2.2, rolloff=0.88, max_dist=24.0) for _ in range(14)]
            self.roamer_step_pool = [self.al.create_source(looping=False, ref_dist=2.6, rolloff=0.85, max_dist=38.0) for _ in range(6)]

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
            for vkey in (
                'oh_shit', 'fuck', 'what', 'kidding', 'what_is_that',
                'red_tree', 'what_soft', 'sees_me', 'get_away', 'im_fucked',
            ):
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
                self.run_boom_base_gain = 1.38
                self.al_run_boom_src.stop()
                self.al_run_boom_src.set_gain(self.run_boom_base_gain)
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

    def is_sarah_playing(self) -> bool:
        if self.al.enabled and self.al_sarah_src is not None:
            return bool(self.al_sarah_src.is_playing())
        if self.pg_fallback:
            return bool(pygame.mixer.Channel(8).get_busy())
        return False

    def is_run_voice_playing(self) -> bool:
        if self.al.enabled and self.al_run_voice_src is not None:
            return bool(self.al_run_voice_src.is_playing())
        if self.enabled:
            return bool(pygame.mixer.Channel(7).get_busy())
        return False

    def play_sarah_voice(self, key: str, muted: bool = False, active: bool = True, priority: bool = False) -> bool:
        """Play one of Sarah's protagonist voice lines (never talks over run_voice.wav)."""
        if muted or not active:
            return False
        if self.is_run_voice_playing():
            return False
        if self.silent:
            self.sarah_voice_count += 1
            return True
        gain_map = {
            'get_away': 1.04,
            'im_fucked': 1.06,
            'sees_me': 1.08,
        }
        vgain = gain_map.get(key, 1.02)
        if self.al.enabled and self.al_sarah_src is not None and key in self.al_sarah_bufs:
            if self.al_sarah_src.is_playing():
                if not priority:
                    return False
                self.al_sarah_src.stop()
            self.al_sarah_src.set_buffer(self.al_sarah_bufs[key])
            self.al_sarah_src.set_gain(vgain)
            self.al_sarah_src.set_pitch(1.0)
            self.al_sarah_src.play()
            self.sarah_voice_count += 1
            self.voice_duck = 1.0
            return True
        if self.pg_fallback and key in self.pg_sarah:
            ch = pygame.mixer.Channel(8)
            if ch.get_busy():
                if not priority:
                    return False
                ch.stop()
            lvl = max(0.20, min(1.0, self.master * 1.02))
            play_at(ch, self.pg_sarah[key], lvl, lvl)
            self.sarah_voice_count += 1
            return True
        return False

    def play_stalker_sub(self, variant: int | None = None, gain: float = 0.96, muted: bool = False, active: bool = True) -> bool:
        """Play a heavy Zimmer / Little Nightmares 808 sub-bass dread drop (zero treble jumpscare!)."""
        if muted or not active:
            return False
        if self.silent:
            self.stalker_sub_count += 1
            return True
        if self.al.enabled and self.al_stalker_sub_src is not None and self.al_stalker_sub:
            if self.al_stalker_sub_src.is_playing():
                return False
            buf = self.al_stalker_sub[int(variant) % len(self.al_stalker_sub)] if variant is not None else self.rng.choice(self.al_stalker_sub)
            self.stalker_sub_base_gain = max(0.2, min(1.25, float(gain)))
            live_g = self.stalker_sub_base_gain * (1.0 - self.voice_duck * 0.44)
            self.al_stalker_sub_src.set_buffer(buf)
            self.al_stalker_sub_src.set_gain(live_g)
            self.al_stalker_sub_src.set_pitch(self.rng.uniform(0.95, 1.03))
            self.al_stalker_sub_src.play()
            self.stalker_sub_count += 1
            self.sub_duck = 1.0
            return True
        return False

    def play_redmode_growl(self, muted: bool = False, active: bool = True) -> bool:
        """Play visceral monster growl on probabilistic Red Mode activation (never on Run-card triggers!)."""
        if muted or not active or self.is_run_voice_playing():
            return False
        if self.silent:
            self.redmode_growl_count += 1
            return True
        if self.al.enabled and self.al_redmode_growl_src is not None and self.al_redmode_growl_buf:
            self.al_redmode_growl_src.stop()
            self.al_redmode_growl_src.set_buffer(self.al_redmode_growl_buf)
            self.al_redmode_growl_src.set_gain(0.86 * (1.0 - self.voice_duck * 0.35))
            self.al_redmode_growl_src.set_pitch(self.rng.uniform(0.94, 1.04))
            self.al_redmode_growl_src.play()
            self.redmode_growl_count += 1
            self.sub_duck = max(self.sub_duck, 0.72)
            return True
        return False

    def play_scissor_shear(self, world_pos, muted: bool = False, active: bool = True, dramatic: bool = False) -> bool:
        """Play crisp 3D metallic scissor shear snap (140889) synced to the Scissor creature's blade snap."""
        if muted or not active:
            return False
        self.scissor_shear_count += 1
        if self.silent or not self.al.enabled or self.al_shear_src is None or not self.al_scissor_shear:
            return True
        # Slots 0..3 are tight blade snaps; slot 4 is the slow metallic slide-open-then-snap
        pool = self.al_scissor_shear if dramatic else self.al_scissor_shear[:4]
        buf = self.rng.choice(pool or self.al_scissor_shear)
        self.al_shear_src.stop()
        self.al_shear_src.set_buffer(buf)
        self.al_shear_src.set_position((float(world_pos[0]), float(world_pos[1]) + 1.55, float(world_pos[2])))
        self.al_shear_src.set_gain(0.84 * (1.0 - self.voice_duck * 0.25))
        self.al_shear_src.set_pitch(self.rng.uniform(0.90, 1.06))
        self.al_shear_src.play()
        return True

    def play_teeth_chatter(self, world_pos, archetype: str = 'scissors', muted: bool = False, active: bool = True) -> bool:
        """Play unsettling 3D skeletal teeth chattering (46284) from Scissor or very close creeping dwellers."""
        if muted or not active:
            return False
        self.teeth_chatter_count += 1
        if self.silent or not self.al.enabled or self.al_chatter_src is None or not self.al_teeth_chatter:
            return True
        if self.al_chatter_src.is_playing():
            return False
        buf = self.rng.choice(self.al_teeth_chatter)
        head_y = 2.55 if archetype == 'scissors' else 1.55
        self.al_chatter_src.set_buffer(buf)
        self.al_chatter_src.set_position((float(world_pos[0]), float(world_pos[1]) + head_y, float(world_pos[2])))
        base_g = 0.78 if archetype == 'scissors' else 0.56
        self.al_chatter_src.set_gain(base_g * (1.0 - self.voice_duck * 0.32))
        self.al_chatter_src.set_pitch(self.rng.uniform(0.84, 0.96) if archetype == 'scissors' else self.rng.uniform(0.92, 1.08))
        self.al_chatter_src.play()
        return True

    def play_redtree_anomaly(self, world_pos, kind: str = 'tremor', muted: bool = False, active: bool = True):
        """Play eerie 3D earthy sub-rumble / cold wood shudder when the Red Tree trembles or sinks into snow."""
        if muted or not active or self.silent or not self.al.enabled or self.al_redtree_sink_src is None:
            return
        if kind == 'sink' and self.al_ice_boom:
            buf = self.rng.choice(self.al_ice_boom)
            gain, pitch = 0.72, self.rng.uniform(0.72, 0.84)
        elif self.al_frost_crack:
            buf = self.rng.choice(self.al_frost_crack)
            gain, pitch = 0.52, self.rng.uniform(0.68, 0.82)
        else:
            return
        self.al_redtree_sink_src.stop()
        self.al_redtree_sink_src.set_buffer(buf)
        self.al_redtree_sink_src.set_position((float(world_pos[0]), float(world_pos[1]) + 2.5, float(world_pos[2])))
        self.al_redtree_sink_src.set_gain(gain * (1.0 - self.voice_duck * 0.30))
        self.al_redtree_sink_src.set_pitch(pitch)
        self.al_redtree_sink_src.play()

    def play_roamer_step(self, world_pos, player_pos=None, archetype: str = 'killer', rain: float = 0.0, muted: bool = False, active: bool = True):
        """Play grounded 3D snow footstep (883836) from a stalking or approaching creature."""
        if muted or not active:
            return
        self.roamer_step_count += 1
        if self.silent or not self.al.enabled or not self.roamer_step_pool:
            return
        bank = self.al_roamer_steps or self.al_steps
        if not bank:
            return
        src = self.roamer_step_pool[self.roamer_step_idx]
        self.roamer_step_idx = (self.roamer_step_idx + 1) % len(self.roamer_step_pool)
        src.stop()
        src.set_buffer(self.rng.choice(bank))
        src.set_position((float(world_pos[0]), float(world_pos[1]) + 0.12, float(world_pos[2])))
        # Deeper, heavier footfall for the towering Scissor creature & bulky monsters
        if archetype == 'scissors':
            pitch = self.rng.uniform(0.76, 0.86)
            gain = 0.78
        elif archetype == 'monster':
            pitch = self.rng.uniform(0.84, 0.94)
            gain = 0.72
        else:
            pitch = self.rng.uniform(0.92, 1.04)
            gain = 0.66
        src.set_gain(gain)
        src.set_pitch(pitch)
        src.play()
        if rain > 0.12 and self.al_wet and self.rng.random() < 0.55:
            # Subtle wet slush layer on creature step during Cold Rain
            src2 = self.roamer_step_pool[self.roamer_step_idx]
            self.roamer_step_idx = (self.roamer_step_idx + 1) % len(self.roamer_step_pool)
            src2.stop()
            src2.set_buffer(self.rng.choice(self.al_wet))
            src2.set_position((float(world_pos[0]), float(world_pos[1]) + 0.12, float(world_pos[2])))
            src2.set_gain(gain * 0.42 * rain)
            src2.set_pitch(pitch)
            src2.play()
        if player_pos is not None:
            d = math.hypot(float(world_pos[0]) - float(player_pos[0]), float(world_pos[2]) - float(player_pos[2]))
            if d < 24.0:
                self.stalker_step_duck = max(self.stalker_step_duck, max(0.35, 1.0 - d / 24.0))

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
        # Subtle, grounded breath ~6 dB quieter so it enhances cold air without taking away from ambience!
        base_g = (0.10 if kind == 'in' else 0.14) + ex * (0.06 if kind == 'in' else 0.08)
        if fast:
            base_g += 0.035
        base_g *= (1.0 - self.voice_duck * 0.65)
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
        if muted or not active or self.silent or not self.al.enabled:
            return
        bank = self.al_roamer_steps or self.al_steps
        if not bank:
            return
        self._play_step_al(self.rng.choice(bank), world_pos, 0.56, self.rng.uniform(0.88, 0.98))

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
        """Drive prominent continuous 3D monster breathing, ALWAYS-ON Scissor teeth chatter & sparse reverse-reverb whispers."""
        if not self.al.enabled or not self.al_roamer_srcs:
            return
        if muted or not active or not roamers:
            for src in self.al_roamer_srcs:
                if src.is_playing():
                    src.stop()
            for bsrc in self.al_roamer_breath_srcs:
                if bsrc.is_playing():
                    bsrc.stop()
            if self.al_scissor_chatter_loop is not None and self.al_scissor_chatter_loop.is_playing():
                self.al_scissor_chatter_loop.stop()
            return

        # Clean transition when entering or leaving Dark Mode
        if dark_mode != self.roamer_was_dark:
            self.roamer_was_dark = dark_mode
            for idx, src in enumerate(self.al_roamer_srcs):
                src.stop()
                self.roamer_next_mumble[idx] = self.age + (1.2 + idx * 1.45 if dark_mode else self.rng.uniform(12.0, 26.0))

        p = np.asarray(player_pos, dtype=float)
        vox_scale = 1.0 - self.voice_duck * 0.36
        scissor_found = False

        for idx, src in enumerate(self.al_roamer_srcs):
            if idx >= len(roamers):
                if src.is_playing():
                    src.stop()
                if idx < len(self.al_roamer_breath_srcs) and self.al_roamer_breath_srcs[idx].is_playing():
                    self.al_roamer_breath_srcs[idx].stop()
                continue
            rm = roamers[idx]
            arch = getattr(rm, 'archetype', '')
            scale_r = float(getattr(rm, 'scale', 1.0))
            head_y = (2.05 if arch == 'scissors' else 1.55) * scale_r
            head_pos = (float(rm.pos[0]), float(rm.pos[1]) + head_y, float(rm.pos[2]))
            dist = math.hypot(float(rm.pos[0]) - float(p[0]), float(rm.pos[2]) - float(p[2]))
            src.set_position(head_pos)

            # 1. PRIMARY SIGNATURE: Continuous loud unmistakable 3D guttural monster breathing (134932)!
            if idx < len(self.al_roamer_breath_srcs):
                bsrc = self.al_roamer_breath_srcs[idx]
                b_lim = 58.0 if dark_mode else 48.0
                if dist < b_lim:
                    bsrc.set_position(head_pos)
                    prox_b = max(0.0, min(1.0, 1.0 - dist / b_lim))
                    # Scissor sits slightly softer on breath so its relentless teeth chattering cuts right through!
                    arch_mul = 0.72 if arch == 'scissors' else (1.10 if arch == 'monster' else 0.96)
                    base_bg = (0.82 + 0.28 * prox_b) if dark_mode else (0.66 + 0.28 * prox_b)
                    bsrc.set_gain(min(1.18, base_bg * arch_mul) * vox_scale)
                    if not bsrc.is_playing():
                        bp = 0.78 if arch == 'scissors' else (0.86 + (idx % 3) * 0.05)
                        bsrc.set_pitch(bp)
                        bsrc.play()
                        self.monster_breath_count += 1
                elif bsrc.is_playing():
                    bsrc.set_gain(0.0)
                    bsrc.stop()

            # 2. APEX SCISSOR SIGNATURE: Teeth are ALWAYS continuously chattering in 3D space!
            if arch == 'scissors' and self.al_scissor_chatter_loop is not None:
                scissor_found = True
                tc_lim = 54.0 if dark_mode else 46.0
                if dist < tc_lim:
                    self.al_scissor_chatter_loop.set_position(head_pos)
                    prox_tc = max(0.0, min(1.0, 1.0 - dist / tc_lim))
                    tc_gain = (0.78 + 0.32 * prox_tc) if dark_mode else (0.64 + 0.30 * prox_tc)
                    self.al_scissor_chatter_loop.set_gain(min(1.12, tc_gain) * (1.0 - self.voice_duck * 0.30))
                    # Slightly faster, more frantic teeth chattering as Scissor closes in!
                    self.al_scissor_chatter_loop.set_pitch(0.92 + 0.14 * prox_tc + (0.06 if dark_mode else 0.0))
                    if not self.al_scissor_chatter_loop.is_playing():
                        self.al_scissor_chatter_loop.play()
                        self.teeth_chatter_count += 1
                elif self.al_scissor_chatter_loop.is_playing():
                    self.al_scissor_chatter_loop.set_gain(0.0)
                    self.al_scissor_chatter_loop.stop()

            # 3. SECONDARY TEXTURE: Sparse, genuinely eerie reverse-reverb backward mumbling (never drowns breathing!)
            if self.al_creature_mumble or self.al_creature_mumble_rev:
                if dark_mode:
                    close_u = max(0.0, min(1.0, 1.0 - dist / 16.0))
                    # Sits cleanly underneath dominant monster breathing & Scissor teeth chatter
                    src.set_gain(min(0.50, (0.34 + close_u * 0.14) * vox_scale))
                    if not src.is_playing() and self.age >= self.roamer_next_mumble[idx] and dist < 68.0:
                        # 92% unmistakable reverse-reverb backward speech in Dark Mode!
                        use_rev = bool(self.al_creature_mumble_rev) and (self.rng.random() < 0.92)
                        bank = self.al_creature_mumble_rev if use_rev else (self.al_creature_mumble or self.al_creature_mumble_rev)
                        src.set_buffer(self.rng.choice(bank))
                        p_lo, p_hi = (0.68, 0.80) if arch == 'scissors' else (0.76, 0.96)
                        src.set_pitch(self.rng.uniform(p_lo, p_hi))
                        src.play()
                        if use_rev:
                            self.mumble_rev_count += 1
                        else:
                            self.mumble_count += 1
                        self.roamer_next_mumble[idx] = self.age + self.rng.uniform(3.4, 8.2)
                else:
                    # Pre-Dark-Mode: rare haunting reverse-reverb whisper from afar (never constant gibberish!)
                    if dist < 36.0:
                        src.set_gain(0.36 * vox_scale)
                        if not src.is_playing() and self.age >= self.roamer_next_mumble[idx]:
                            use_rev = bool(self.al_creature_mumble_rev) and (self.rng.random() < 0.65)
                            bank = self.al_creature_mumble_rev if use_rev else (self.al_creature_mumble or self.al_creature_mumble_rev)
                            src.set_buffer(self.rng.choice(bank))
                            p_lo, p_hi = (0.70, 0.82) if arch == 'scissors' else (0.78, 0.94)
                            src.set_pitch(self.rng.uniform(p_lo, p_hi))
                            src.play()
                            if use_rev:
                                self.mumble_rev_count += 1
                            else:
                                self.mumble_count += 1
                            self.roamer_next_mumble[idx] = self.age + self.rng.uniform(16.0, 32.0)
                    else:
                        if src.is_playing():
                            src.stop()

        if not scissor_found and self.al_scissor_chatter_loop is not None and self.al_scissor_chatter_loop.is_playing():
            self.al_scissor_chatter_loop.stop()

    def stop_monster_audio(self):
        """Immediately silence all monster/creature 3D sources while preserving Red Tree & winter atmosphere."""
        if not self.al.enabled:
            return
        for src in (
            self.al_event_creature, self.al_shear_src, self.al_chatter_src,
            self.al_scissor_chatter_loop, self.al_stalker_sub_src, self.al_redmode_growl_src,
        ):
            if src is not None:
                src.stop()
        for src in self.al_roamer_srcs:
            src.stop()
        for bsrc in self.al_roamer_breath_srcs:
            bsrc.stop()
        for src in self.roamer_step_pool:
            src.stop()
        self.roamer_was_dark = False

    def reset_biome(self):
        if self.al.enabled:
            for src in (
                self.al_event_ice, self.al_event_forest, self.al_event_frost, self.al_event_cabin,
                self.al_event_horror, self.al_event_creature, self.al_shear_src, self.al_chatter_src,
                self.al_scissor_chatter_loop, self.al_redtree_sink_src,
                self.al_run_boom_src, self.al_run_voice_src, self.al_sarah_src,
                self.al_stalker_sub_src, self.al_redmode_growl_src,
            ):
                if src is not None:
                    src.stop()
            for src in self.al_roamer_srcs:
                src.stop()
            for bsrc in self.al_roamer_breath_srcs:
                bsrc.stop()
            for src in self.roamer_step_pool:
                src.stop()
            self.roamer_was_dark = False
            for s_rt in self.al_redtree:
                s_rt.set_gain(0.0)
                s_rt.stop()
            for opt_rt in (self.al_redtree_sub, self.al_lake_red_bed):
                if opt_rt is not None:
                    opt_rt.set_gain(0.0)
                    opt_rt.stop()
            self.redtree_active_idx = -1
            if self.al_radio is not None:
                self.al_radio.set_gain(0.0)
            if self.al_hearth_fire is not None:
                self.al_hearth_fire.set_gain(0.0)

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
        roamers=None, dark_mode_converge=False, whiteout=0.0, red_tree_stare=0.0,
    ):
        self.step_duck = max(0.0, self.step_duck - dt / 0.30)
        self.stalker_step_duck = max(0.0, self.stalker_step_duck - dt / 0.38)
        v_talking = self.is_sarah_playing() or self.is_run_voice_playing()
        v_target = 1.0 if v_talking else 0.0
        self.voice_duck += (v_target - self.voice_duck) * min(1.0, dt * (9.0 if v_talking else 2.2))
        sub_active = (
            (self.al_stalker_sub_src is not None and self.al_stalker_sub_src.is_playing())
            or (self.al_run_boom_src is not None and self.al_run_boom_src.is_playing())
        )
        s_target = 1.0 if sub_active else 0.0
        self.sub_duck += (s_target - self.sub_duck) * min(1.0, dt * (11.0 if sub_active else 1.8))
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

        # Live vocal-safe sidechain ducking on active heavy sub-bass one-shots so Sarah NEVER gets buried!
        if self.al_stalker_sub_src is not None and self.al_stalker_sub_src.is_playing():
            self.al_stalker_sub_src.set_gain(self.stalker_sub_base_gain * (1.0 - self.voice_duck * 0.44))
        if self.al_run_boom_src is not None and self.al_run_boom_src.is_playing():
            self.al_run_boom_src.set_gain(self.run_boom_base_gain * (1.0 - self.voice_duck * 0.24))

        p = np.asarray(pos, dtype=float)
        rt_near = max(0.0, min(1.0, float(red_tree_near)))
        rtd = max(0.0, min(1.0, float(red_tree_dark)))
        # Quiet Snow cryogenic acoustic absorption: fresh falling snow genuinely muffles wind/air so quiet sounds pierce!
        hush = (1.0 - quiet_snow * 0.72) * (1.0 - rt_near * 0.42) * (1.0 - rain * 0.45)
        # Dynamic bed ducking: carves clean headroom when Sarah speaks, stalkers step closely, or heavy 808 sub-drops hit!
        bed_duck = (
            (1.0 - self.step_duck * 0.18)
            * (1.0 - self.voice_duck * 0.34)
            * (1.0 - self.stalker_step_duck * 0.22)
        )
        low_duck = bed_duck * (1.0 - self.sub_duck * 0.32)

        # 1. Directional Upwind Air, Snowstorm Powder & Real Heavy-Bass Howling Storm (505999) + Cabin Window Draft (69512)
        self.al_air_up.set_position(p - wdir * 4.5 + np.array([0.0, 0.35, 0.0]))
        self.al_air_back.set_position(p + wdir * 8.0 + np.array([0.0, 0.2, 0.0]))
        self.al_powder.set_position(p - wdir * 3.2 + np.array([0.0, -0.35, 0.0]))

        # Boreal Taiga dense spruce canopy muffles ground-level air slightly while crowns rustle overhead
        canopy_hush = 1.0 - canopy * 0.24 if biome_id == 0 else 1.0
        air_lvl = (0.12 + gust * 0.36) * canopy_hush * (1.0 - shelter * 0.76) * (1.0 - ice_fog * 0.14) * hush * low_duck * wind_gain
        pow_lvl = (0.02 + gust * gust * 0.32) * (1.0 - shelter * 0.88) * (1.0 - rain * 0.88) * hush * bed_duck * wind_gain
        self.al_air_up.set_gain(air_lvl * 0.78)
        self.al_air_back.set_gain(air_lvl * 0.26)
        self.al_powder.set_gain(pow_lvl)

        in_cabin = (biome_id == 3) and (shelter > 0.35)
        if self.al_storm_howl is not None:
            # Real deep-bass howling winter storm swells during Whiteout, strong gusts & exposed Alpine Ridge!
            ridge_boost = 0.28 if biome_id == 2 else 0.0
            storm_drive = max(float(whiteout) * 1.08, max(0.0, gust - 0.20) * 1.18 + ridge_boost)
            storm_drive = max(0.0, min(1.0, storm_drive))
            storm_shelter = 1.0 - shelter * 0.68
            # Subtle pulsing arctic pressure swell during full Whiteout
            wo_pulse = 1.0 + 0.14 * float(whiteout) * math.sin(t * 0.38)
            storm_g = 0.56 * storm_drive * wo_pulse * storm_shelter * (1.0 - quiet_snow * 0.74) * (1.0 - rtd * 0.58) * low_duck * wind_gain
            self.al_storm_howl.set_gain(min(0.74, storm_g))

        if self.al_window_wind is not None:
            # Haunting cabin window/eave whistling draft when sheltered inside Timber Outpost, plus keening Alpine Ridge whistle!
            cabin_draft = shelter * (0.28 + 0.52 * max(gust, float(whiteout), rain * 0.65)) if biome_id == 3 else 0.0
            ridge_whistle = (0.34 * max(0.0, gust - 0.18) + 0.18 * float(aurora)) if biome_id == 2 else (0.10 * float(aurora) * max(0.0, gust - 0.15))
            win_g = max(cabin_draft, ridge_whistle) * (1.0 - quiet_snow * 0.55) * (1.0 - rtd * 0.62) * bed_duck * max(0.55, wind_gain)
            self.al_window_wind.set_gain(min(0.74, win_g))

        # 2. Moving 3D Wind-Gust Sweep Front (stronger katabatic sweeps on exposed Alpine Ridge!)
        if active and gust > (0.10 if biome_id == 2 else 0.14) and quiet_snow < 0.7:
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
                    self.gust_duration = self.rng.uniform(4.2, 7.8) / (0.65 + gust * 0.75)
                    cd_scale = 0.68 if biome_id == 2 else 1.0
                    self.gust_cooldown = self.rng.uniform(1.4, 5.8) * (1.15 - gust * 0.85) * cd_scale
                    self.al_gust.set_gain(0.0)
                else:
                    along = -28.0 + 56.0 * frac
                    gpos = p + wdir * along + wperp * (self.gust_side * self.gust_offset) + np.array([0.0, 0.8, 0.0])
                    self.al_gust.set_position(gpos)
                    env = math.sin(math.pi * frac) ** 1.4
                    katabatic = 1.24 if biome_id == 2 else 1.0
                    self.al_gust.set_gain((0.12 + gust * 0.48) * katabatic * env * (1.0 - shelter * 0.78) * (1.0 - rain * 0.45) * bed_duck * wind_gain)
                    self.al_gust.set_pitch(0.88 + gust * 0.26)
        else:
            self.al_gust.set_gain(0.0)

        # 3. 3D Positioned Nearby Spruce/Pine Grove Canopy Rustle
        trees = nearest_trees or []
        pine_base = (0.06 + gust * 0.42) * (1.0 - quiet_snow * 0.70) * (1.0 - rain * 0.35) * bed_duck * env_gain
        for idx, src in enumerate((self.al_pine_a, self.al_pine_b)):
            if idx < len(trees):
                tx, ty, tz, tdist = trees[idx]
                src.set_position((tx, ty, tz))
                prox = max(0.0, min(1.0, 1.0 - tdist / 42.0))
                src.set_gain(pine_base * (0.25 + 0.75 * prox))
            else:
                src.set_gain(0.0)

        # 4. Balanced Multi-Layer Real Cold Rain + Dark Forest Horror Ambience (zero clipping, true shelter acoustics!)
        squall_wave = 0.76 + 0.24 * math.sin(t * 0.21 + float(p[0]) * 0.025) * math.cos(t * 0.13 - float(p[2]) * 0.02)
        rt_rain_keep = 1.0 - rtd * 0.45
        if self.al_rain_horror is not None:
            # Peak of rain_horror.wav is -0.5 dBFS (0.94); 0.78 keeps rich full-range weight with safe bus headroom!
            # Real acoustic shelter muffling inside the cabin lets wood-roof rain & window draft shine!
            rain_horror_gain = 0.78 * rain * (1.0 - shelter * 0.56) * rt_rain_keep * low_duck
            self.al_rain_horror.set_gain(rain_horror_gain)
            self.al_rain.set_position(p - wdir * 2.2 + np.array([0.0, 2.5, 0.0]))
            self.al_rain.set_gain(0.56 * rain * squall_wave * (1.0 - shelter * 0.78) * rt_rain_keep * bed_duck * env_gain)
            if self.al_rain_far is not None:
                self.al_rain_far.set_position(p - wdir * 12.0 + np.array([0.0, 4.5, 0.0]))
                self.al_rain_far.set_gain(0.24 * rain * (1.0 - shelter * 0.52) * rt_rain_keep * bed_duck * env_gain)
            if self.al_rain_reflect is not None:
                refl_env = 0.28 if biome_id == 1 else (0.72 if biome_id == 2 else 0.85)
                self.al_rain_reflect.set_position(p + wdir * 4.5 + np.array([0.0, 1.4, 0.0]))
                self.al_rain_reflect.set_gain(0.22 * rain * refl_env * (1.0 - shelter * 0.65) * rt_rain_keep * bed_duck * env_gain)
        else:
            self.al_rain.set_position(p - wdir * 2.2 + np.array([0.0, 2.5, 0.0]))
            self.al_rain.set_gain(0.68 * rain * squall_wave * (1.0 - shelter * 0.78) * bed_duck * env_gain)
            if self.al_rain_far is not None:
                self.al_rain_far.set_position(p - wdir * 12.0 + np.array([0.0, 4.5, 0.0]))
                self.al_rain_far.set_gain(0.46 * rain * (1.0 - shelter * 0.55) * bed_duck * env_gain)
            if self.al_rain_reflect is not None:
                refl_env = 0.28 if biome_id == 1 else (0.72 if biome_id == 2 else 0.85)
                self.al_rain_reflect.set_position(p + wdir * 4.5 + np.array([0.0, 1.4, 0.0]))
                self.al_rain_reflect.set_gain(0.38 * rain * refl_env * (1.0 - shelter * 0.65) * bed_duck * env_gain)

        # Intimate outdoors-only close rain-on-hood/jacket stereo patter (114521) — vanishes immediately under roof/canopy!
        if self.al_rain_hood is not None:
            exposed = max(0.0, 1.0 - shelter) ** 1.8
            self.al_rain_hood.set_gain(0.30 * rain * squall_wave * exposed * rt_rain_keep * bed_duck * env_gain)

        # Real heavy timber roof/dock rain (810692): Timber Outpost cabin roof/porch AND Frozen Lake wooden dock!
        if biome_id == 3:
            self.al_rain_roof.set_position((0.0, float(p[1]) + 2.4, 0.4))
            outpost_d = math.hypot(float(p[0]), float(p[2]))
            roof_gain = 0.66 * shelter if in_cabin else 0.26 * max(0.0, 1.0 - outpost_d / 16.0)
        elif biome_id == 1:
            dock_d = math.hypot(float(p[0]) - 11.0, float(p[2]) + 210.7)
            self.al_rain_roof.set_position((11.0, LAKE_LEVEL + 0.5, -210.7))
            roof_gain = 0.42 * max(0.0, 1.0 - dock_d / 14.0)
        else:
            self.al_rain_roof.set_position((float(p[0]), float(p[1]) + 4.0, float(p[2])))
            roof_gain = 0.0
        self.al_rain_roof.set_gain(roof_gain * rain * rt_rain_keep * bed_duck * env_gain)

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

        # 5c. Timber Outpost Unreliable Brass Field Radio + Warm 3D Hearth Campfire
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

        if self.al_hearth_fire is not None:
            if biome_id == 3:
                hp = hearth_world_pos(3)
                hdist = float(np.linalg.norm(np.asarray(hp, dtype=float) - p))
                prox_h = max(0.0, 1.0 - max(0.0, hdist - 1.4) / 18.0) ** 1.35
                if prox_h > 0.004:
                    self.al_hearth_fire.set_position((float(hp[0]), float(hp[1]), float(hp[2])))
                    # Cozy crackling campfire warmth inside shelter, fading eerily in Red Tree Dark Mode
                    self.al_hearth_fire.set_gain(0.42 * prox_h * (1.0 - rain * 0.24) * (1.0 - rtd * 0.86) * bed_duck * env_gain)
                else:
                    self.al_hearth_fire.set_gain(0.0)
            else:
                self.al_hearth_fire.set_gain(0.0)

        # 5d. Red Tree Space-Horror Track + Heavy Zimmer Sub-Bass Looming Pulse + Frozen Lake Red Mode Bed!
        lake_red_mode = (biome_id == 1) and (self.al_lake_red_bed is not None)
        if self.al_redtree:
            sel = int(red_tree_track) % len(self.al_redtree)
            rt_drive = max(rtd, rt_near * 0.58)
            lake_trim = 0.72 if lake_red_mode else 1.0
            for idx, s_rt in enumerate(self.al_redtree):
                if idx == sel and rt_drive > 0.005:
                    target_g = 1.04 * lake_trim * rt_drive * max(0.85, env_gain) * (1.0 - self.voice_duck * 0.28)
                    if not s_rt.is_playing():
                        s_rt.play()
                    s_rt.set_gain(target_g)
                else:
                    s_rt.set_gain(0.0)
                    if s_rt.is_playing():
                        s_rt.stop()
            self.redtree_active_idx = sel if rt_drive > 0.005 else -1
            if rtd > 0.05:
                hush_rt = 1.0 - rtd * 0.74
                self.al_air_up.set_gain(air_lvl * 0.78 * hush_rt)
                self.al_air_back.set_gain(air_lvl * 0.26 * hush_rt)
                self.al_powder.set_gain(pow_lvl * hush_rt)

        # Heavy brooding sub-bass foundation during Red Tree stare build-up & Dark Mode (vocal-safe sidechain ducked!)
        stare_u = max(0.0, min(1.0, float(red_tree_stare)))
        if self.al_redtree_sub is not None:
            sub_drive = max(rtd * 0.85, stare_u * 0.72, rt_near * 0.36)
            if sub_drive > 0.01:
                if not self.al_redtree_sub.is_playing():
                    self.al_redtree_sub.play()
                lake_sub_trim = 0.62 if lake_red_mode else 1.0
                self.al_redtree_sub.set_gain(
                    0.68 * lake_sub_trim * sub_drive * (1.0 - self.sub_duck * 0.35) * (1.0 - self.voice_duck * 0.46) * max(0.80, env_gain)
                )
            else:
                self.al_redtree_sub.set_gain(0.0)
                if self.al_redtree_sub.is_playing():
                    self.al_redtree_sub.stop()

        # Frozen Lake Red/Dark Mode eerie ambient bed (134930 — ultra-deep 99 Hz abyss under black ice!)
        if self.al_lake_red_bed is not None:
            lake_drive = max(rtd, stare_u * 0.74, rt_near * 0.50) if biome_id == 1 else 0.0
            if lake_drive > 0.01:
                if not self.al_lake_red_bed.is_playing():
                    self.al_lake_red_bed.play()
                self.al_lake_red_bed.set_gain(
                    0.82 * lake_drive * (1.0 - self.voice_duck * 0.42) * max(0.85, env_gain)
                )
            else:
                self.al_lake_red_bed.set_gain(0.0)
                if self.al_lake_red_bed.is_playing():
                    self.al_lake_red_bed.stop()

        # 5e. Per-roamer 3D spatial mumbling (forward + occasional reversed pre-Dark-Mode, full backward chorus in Dark Mode!)
        self.update_roamers(roamers, pos, dark_mode=bool(dark_mode_converge), active=active, muted=muted)

        if self.mute:
            return

        # 6. 3D Spatial Real Field-Recorded Water Droplets (anchored to cabin eaves, wooden dock & spruce/pine crowns!)
        if rain > 0.08 and self.al_droplets and self.age >= self.next_droplet:
            src = self.drop_pool[self.drop_pool_idx]
            self.drop_pool_idx = (self.drop_pool_idx + 1) % len(self.drop_pool)
            src.stop()
            # Choose material-matched real field-recorded droplet bank:
            #   0..3: icy foliage ticks (413854), 4..8: close cloth/slush drops (114521), 9..11: woody eave/dock drops (810692)
            outpost_near = (biome_id == 3) and (math.hypot(float(p[0]), float(p[2])) < 14.0)
            dock_near = (biome_id == 1) and (math.hypot(float(p[0]) - 11.0, float(p[2]) + 210.7) < 12.0)
            if outpost_near and (not in_cabin or self.rng.random() < 0.55):
                buf = self.al_droplets[self.rng.randint(9, min(11, len(self.al_droplets) - 1))]
                dpos = (self.rng.uniform(-4.8, 4.8), float(p[1]) - 0.5 + self.rng.uniform(0.0, 1.4), 5.8 + self.rng.uniform(-0.30, 0.30))
                dgain = 0.54 * rain * (0.42 if in_cabin else 1.0) * bed_duck * env_gain
            elif dock_near:
                buf = self.al_droplets[self.rng.randint(9, min(11, len(self.al_droplets) - 1))]
                dpos = (11.0 + self.rng.uniform(-2.2, 2.2), LAKE_LEVEL + 0.45, -210.7 + self.rng.uniform(-4.5, 4.5))
                dgain = 0.52 * rain * bed_duck * env_gain
            elif trees and not in_cabin and self.rng.random() < 0.65:
                buf = self.al_droplets[self.rng.randint(0, min(8, len(self.al_droplets) - 1))]
                tx, ty, tz, _ = self.rng.choice(trees)
                dpos = (tx + self.rng.uniform(-1.8, 1.8), max(0.3, float(p[1]) + self.rng.uniform(-0.8, 1.8)), tz + self.rng.uniform(-1.8, 1.8))
                dgain = 0.48 * rain * bed_duck * env_gain
            elif not in_cabin:
                buf = self.al_droplets[self.rng.randint(0, min(8, len(self.al_droplets) - 1))]
                ang = self.rng.uniform(0.0, math.tau)
                r = self.rng.uniform(1.1, 6.2)
                dpos = (float(p[0]) + math.cos(ang) * r, float(p[1]) - 1.2 + self.rng.uniform(0.0, 0.6), float(p[2]) + math.sin(ang) * r)
                dgain = 0.42 * rain * (1.0 - shelter * 0.65) * bed_duck * env_gain
            else:
                dgain = 0.0
                buf = self.al_droplets[0]
                dpos = (0.0, 0.0, 0.0)
            if dgain > 0.01:
                src.set_buffer(buf)
                src.set_position(dpos)
                src.set_gain(dgain)
                src.set_pitch(self.rng.uniform(0.90, 1.12))
                src.play()
                self.droplet_events += 1
            self.next_droplet = self.age + self.rng.uniform(0.09, 0.28) / max(0.25, rain)

        # 7. Frozen Lake Thermal Ice Fractures, Dispersive "Singing Ice" & Subterranean Heavy-Bass Ice Booms
        if biome_id == 1 and (self.al_ice_crack or self.al_ice_sing or self.al_ice_boom):
            lake_dist = math.hypot(float(p[0]), float(p[2]))
            lake_prox = max(0.0, min(1.0, 1.35 - lake_dist / 340.0))
            if lake_prox > 0.1 and self.age >= self.next_ice_crack and not self.al_event_ice.is_playing():
                ang = self.rng.uniform(0.0, math.tau)
                roll = self.rng.random()
                if roll < 0.36 and self.al_ice_sing:
                    buf = self.rng.choice(self.al_ice_sing)
                    r = self.rng.uniform(22.0, 58.0)
                    igain = (0.30 + 0.22 * lake_prox) * (1.0 - rain * 0.65) * bed_duck * env_gain
                    ipitch = self.rng.uniform(0.90, 1.12)
                elif roll < 0.66 and self.al_ice_boom:
                    buf = self.rng.choice(self.al_ice_boom)
                    r = self.rng.uniform(16.0, 52.0)
                    # Subterranean black-ice thermal thunder rolls stronger in frigid night / blue hour!
                    igain = (0.48 + 0.24 * lake_prox + 0.14 * float(aurora)) * (1.0 - rain * 0.55) * low_duck * env_gain
                    ipitch = self.rng.uniform(0.86, 1.06)
                else:
                    buf = self.rng.choice(self.al_ice_crack or self.al_ice_sing or self.al_ice_boom)
                    r = self.rng.uniform(18.0, 72.0)
                    igain = (0.32 + 0.24 * lake_prox) * (1.0 - rain * 0.45) * bed_duck * env_gain
                    ipitch = self.rng.uniform(0.88, 1.10)
                ix = max(-180.0, min(180.0, float(p[0]) + math.cos(ang) * r))
                iz = max(-180.0, min(180.0, float(p[2]) + math.sin(ang) * r))
                self.al_event_ice.set_buffer(buf)
                self.al_event_ice.set_position((ix, LAKE_LEVEL, iz))
                self.al_event_ice.set_gain(min(0.82, igain))
                self.al_event_ice.set_pitch(ipitch)
                self.al_event_ice.play()
                self.ice_events += 1
                cold_pace = 0.78 if (aurora > 0.35 or snow_cold > 0.72) else 1.0
                self.next_ice_crack = self.age + self.rng.uniform(9.5, 22.0) * cold_pace

        # 8. Real 3D Snow & Ice Sloughing off Spruce/Pine Boughs
        if trees and self.al_slough and rain < 0.35 and self.age >= self.next_forest_cue and not self.al_event_forest.is_playing():
            tx, ty, tz, _ = self.rng.choice(trees)
            self.al_event_forest.set_buffer(self.rng.choice(self.al_slough))
            self.al_event_forest.set_position((tx, ty, tz))
            self.al_event_forest.set_gain(0.42 * bed_duck * env_gain)
            self.al_event_forest.set_pitch(self.rng.uniform(0.92, 1.08))
            self.al_event_forest.play()
            self.forest_events += 1
            self.next_forest_cue = self.age + self.rng.uniform(14.0, 32.0)

        # 9. Boreal Taiga / Sub-Zero Pine-Trunk Sap Frost-Cracks (startlingly crisp in Quiet Snow & Polar Night!)
        if trees and self.al_frost_crack and self.al_event_frost is not None and rain < 0.22 and snow_cold > 0.45:
            if self.age >= self.next_frost_crack and not self.al_event_frost.is_playing():
                tx, ty, tz, _ = self.rng.choice(trees)
                self.al_event_frost.set_buffer(self.rng.choice(self.al_frost_crack))
                self.al_event_frost.set_position((tx, float(p[1]) + self.rng.uniform(0.6, 3.2), tz))
                cold_gain = (0.38 + 0.22 * max(float(aurora), float(quiet_snow))) * (1.0 - rtd * 0.45) * bed_duck * env_gain
                self.al_event_frost.set_gain(cold_gain)
                self.al_event_frost.set_pitch(self.rng.uniform(0.88, 1.12))
                self.al_event_frost.play()
                self.frost_crack_events += 1
                self.next_frost_crack = self.age + self.rng.uniform(11.0, 26.0) * (0.80 if biome_id == 0 else 1.25)

        # 10. Timber Outpost Dry Log-Cabin Thermal Settling Creaks (inside shelter in sub-zero air)
        if in_cabin and self.al_cabin_creak and self.al_event_cabin is not None and rtd < 0.35:
            if self.age >= self.next_cabin_creak and not self.al_event_cabin.is_playing():
                wall_pos = (
                    self.rng.choice((-3.8, 3.8)),
                    float(p[1]) + self.rng.uniform(0.4, 2.2),
                    self.rng.uniform(-3.2, 2.8),
                )
                self.al_event_cabin.set_buffer(self.rng.choice(self.al_cabin_creak))
                self.al_event_cabin.set_position(wall_pos)
                self.al_event_cabin.set_gain(0.44 * bed_duck * env_gain)
                self.al_event_cabin.set_pitch(self.rng.uniform(0.88, 1.10))
                self.al_event_cabin.play()
                self.cabin_creak_events += 1
                self.next_cabin_creak = self.age + self.rng.uniform(13.0, 29.0)

    def close(self):
        self.al.close()


Soundscape = WinterSoundscape
