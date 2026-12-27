"""Subtle, slow-burn atmospheric winter unease director (always gently active, zero jumpscares).

Coordinates five ambiguous boreal anomalies:
  1. Unexplained foreign boot footprints crossing the snow ahead into the pines
  2. A tall still peripheral silhouette tucked between trees in fog/night (vanishes if stared at or approached)
  3. A haunted distant brutalist monolith (nodding to Archive/monuments-v8) emerging only in thick fog/whiteout
  4. Rare single phantom boot crunch behind the walker shortly after stopping
  5. Subtle Timber Outpost lantern flicker when something unseen passes outside the clearing
"""
from __future__ import annotations
import math
import random
import numpy as np
from biomes import biome_macro_height, red_tree_world_pos, LAKE_LEVEL, is_on_ice


class UneaseDirector:
    def __init__(self, seed: int = 197903):
        self.rng = random.Random(seed)
        self.age = 0.0

        # Foreign footprints
        self.next_tracks = self.rng.uniform(32.0, 58.0)
        self.pending_stamps: list[tuple[float, float, float, int, float]] = []

        # Peripheral still figure
        self.figure_inst: np.ndarray | None = None
        self.figure_pos: np.ndarray | None = None
        self.figure_stare_t = 0.0
        self.figure_life = 0.0
        self.next_figure = self.rng.uniform(26.0, 52.0)

        # Phantom single footstep behind walker after stopping
        self.still_time = 0.0
        self.was_walking = False
        self.next_phantom_step = self.rng.uniform(45.0, 88.0)

        # Timber Outpost lantern flicker pulse
        self.flicker_left = 0.0
        self.next_flicker = self.rng.uniform(42.0, 85.0)
        self.lantern_mul = 1.0

        # Distant spatial dread swell cooldown
        self.next_swell = self.rng.uniform(35.0, 72.0)

        # Red Tree Two-Stage Stare Horror Anomaly:
        #   - Partial stare (0.35s..3.4s): creeps darker & aurora bleeds red, IMMEDIATELY reverts if you look away!
        #   - Full stare (>= 3.4s): locks pitch darkness + blood-red aurora + green vision aura + prowling biome creature!
        self.red_tree_stare = 0.0
        self.red_tree_away = 0.0
        self.red_tree_lock_t = 0.0
        self.red_tree_dark = 0.0
        self.red_tree_near = 0.0
        self.red_tree_active = False
        self.red_tree_track = self.rng.randint(0, 1)
        self.red_tree_periph = False
        self.next_creature = 0.0
        self.run_card_triggered = False

        # Red Tree uncanny mind-games:
        #   - Occasional subtle violent shudder/tremor every 11..26s when nearby
        #   - Occasional gaslighting ground-sink: smoothly sinks into the snow when glanced at,
        #     then silently pops straight back up once you turn completely away!
        self.red_tree_shake = 0.0
        self.red_tree_shake_left = 0.0
        self.next_red_shake = self.rng.uniform(11.0, 22.0)
        self.red_tree_sink = 0.0
        self.red_tree_sink_state = 'up'  # 'up' | 'sinking' | 'hidden'
        self.red_tree_glance_t = 0.0
        self.next_red_sink = 14.0
        self.red_tree_sinks_triggered = 0
        self.red_tree_tremors_triggered = 0

        # Haunted distant monolith (one fixed distant bearing per biome, visible only in thick whiteout/fog)
        self.monolith_coords = {
            0: (48.0, 182.0, 0.35),     # Boreal Taiga far northern ridge
            1: (-52.0, 165.0, -0.45),   # Frozen Lake far misty opposite shoreline
            2: (62.0, 178.0, 0.20),     # Alpine Ridge far pass crest
            3: (-58.0, -168.0, 0.55),   # Timber Outpost far northern treeline behind shelter
        }
        self.monolith_inst: np.ndarray | None = None
        self.monolith_pos: np.ndarray | None = None
        self.monolith_strength = 0.0

    def reset_biome(self):
        self.figure_inst = None
        self.figure_pos = None
        self.figure_stare_t = 0.0
        self.figure_life = 0.0
        self.flicker_left = 0.0
        self.lantern_mul = 1.0
        self.pending_stamps.clear()
        self.red_tree_stare = 0.0
        self.red_tree_away = 0.0
        self.red_tree_lock_t = 0.0
        self.red_tree_dark = 0.0
        self.red_tree_near = 0.0
        self.red_tree_active = False
        self.red_tree_periph = False
        self.next_creature = 0.0
        self.run_card_triggered = False
        self.red_tree_shake = 0.0
        self.red_tree_shake_left = 0.0
        self.next_red_shake = self.age + self.rng.uniform(11.0, 22.0)
        self.red_tree_sink = 0.0
        self.red_tree_sink_state = 'up'
        self.red_tree_glance_t = 0.0
        self.next_red_sink = self.age + 14.0

    def update(
        self,
        dt: float,
        pos: np.ndarray,
        forward: np.ndarray,
        speed: float,
        biome_id: int,
        cycle,
        daylight: float,
        paused: bool = False,
        stalker_active_near: bool = False,
        monsters_enabled: bool = True,
    ):
        """Advance all subtle unease systems. Returns dict of optional one-shot audio/UI triggers."""
        events = {
            'phantom_step': None,
            'horror_swell': None,
            'creature': None,
            'run_card': False,
            'red_mode_locked': False,
            'is_aurora_night': False,
            'red_tree_tremor': None,
            'red_tree_sink': None,
        }
        if dt <= 0.0:
            return events
        self.age += dt

        p = np.asarray(pos, dtype=float)
        fx, fz = float(forward[0]), float(forward[2])
        fn = math.hypot(fx, fz)
        if fn > 1e-5:
            fx /= fn
            fz /= fn
        else:
            fx, fz = 0.0, 1.0

        # Atmospheric eeriness weight (still active gently everywhere, richer in fog, whiteout, twilight & night)
        mood = max(
            float(cycle.whiteout),
            float(cycle.ice_fog) * 0.92,
            (1.0 - float(daylight)) * 0.85,
            float(cycle.rain) * 0.45,
        )

        # ---- 0. Uncanny Red Tree Two-Stage Stare Anomaly ----
        # Unless you stare long enough (>= 3.4s), looking away IMMEDIATELY reverts darkness & red aurora!
        rt = red_tree_world_pos(biome_id)
        rt_center = np.array([float(rt[0]), float(rt[1]) + 5.2, float(rt[2])], dtype=float)
        to_rt = rt_center - p
        rt_dist = float(np.linalg.norm(to_rt))
        # Proximity aura reaches 26 m around the Red Tree so one of the two horror space sounds plays clearly!
        self.red_tree_near = max(0.0, min(1.0, 1.0 - max(0.0, rt_dist - 4.0) / 22.0))
        f3 = np.asarray(forward, dtype=float)
        f3_n = float(np.linalg.norm(f3))
        if f3_n > 1e-5:
            f3 = f3 / f3_n
        rt_dot = float(np.dot(to_rt / max(rt_dist, 1e-4), f3))

        # ---- 0a. Red Tree Psychological Mind-Games: Occasional Subtle Violent Tremor & Gaslighting Ground-Sink! ----
        if not paused:
            # 1) Gaslighting ground-sink (pre-Dark-Mode ONLY!):
            #    When glancing at the Red Tree from mid-distance (26..115m), occasionally sinks smoothly into
            #    the snow leaving nothing there — then silently returns the instant you turn away (rt_dot < -0.22)!
            if self.red_tree_active:
                self.red_tree_sink_state = 'up'
                self.red_tree_sink = max(0.0, self.red_tree_sink - dt * 1.4)
            elif self.red_tree_sink_state == 'up':
                self.red_tree_sink = 0.0
                if (
                    self.age >= self.next_red_sink
                    and 26.0 <= rt_dist <= 115.0
                    and 0.66 <= rt_dot <= 0.995
                    and self.red_tree_stare < 2.0
                ):
                    self.red_tree_glance_t += dt
                    if self.red_tree_glance_t >= 0.75:
                        self.red_tree_glance_t = 0.0
                        if self.rng.random() < 0.45:
                            self.red_tree_sink_state = 'sinking'
                            self.red_tree_stare = 0.0
                            self.red_tree_sinks_triggered += 1
                            events['red_tree_sink'] = rt.copy()
                        else:
                            self.next_red_sink = self.age + self.rng.uniform(28.0, 52.0)
                else:
                    self.red_tree_glance_t = max(0.0, self.red_tree_glance_t - dt * 1.2)
            elif self.red_tree_sink_state == 'sinking':
                # Smoothly drag the crimson tree straight down into the earth over ~2.1s!
                self.red_tree_sink = min(1.0, self.red_tree_sink + dt * 0.48)
                self.red_tree_stare = max(0.0, self.red_tree_stare - dt * 2.5)
                if self.red_tree_sink >= 1.0:
                    self.red_tree_sink_state = 'hidden'
            elif self.red_tree_sink_state == 'hidden':
                self.red_tree_sink = 1.0
                # The moment you turn completely away and look elsewhere, it silently pops right back up!
                if rt_dot < -0.22:
                    self.red_tree_sink_state = 'up'
                    self.red_tree_sink = 0.0
                    self.next_red_sink = self.age + self.rng.uniform(42.0, 78.0)

            # 2) Occasional brief subtle violent shudder/tremor while visible & upright!
            if self.red_tree_sink < 0.12 and rt_dist < 125.0:
                if self.red_tree_shake_left > 0.0:
                    self.red_tree_shake_left = max(0.0, self.red_tree_shake_left - dt)
                    self.red_tree_shake = min(1.0, self.red_tree_shake_left / 0.25)
                else:
                    self.red_tree_shake = 0.0
                    if self.age >= self.next_red_shake:
                        self.red_tree_shake_left = self.rng.uniform(0.45, 0.92)
                        self.red_tree_shake = 1.0
                        self.next_red_shake = self.age + self.rng.uniform(11.0, 26.0)
                        self.red_tree_tremors_triggered += 1
                        events['red_tree_tremor'] = rt.copy()
            else:
                self.red_tree_shake = 0.0
                self.red_tree_shake_left = 0.0

        tree_visible = self.red_tree_sink < 0.35
        self.red_tree_periph = (not paused) and tree_visible and (rt_dist < 72.0) and (0.48 <= rt_dot <= 0.90)
        staring_red = (not paused) and tree_visible and (rt_dist < 88.0) and (rt_dot > 0.90)
        is_aurora_night = (float(cycle.aurora) > 0.30) and (float(cycle.overcast) < 0.65) and (float(daylight) < 0.30)
        events['is_aurora_night'] = is_aurora_night
        if staring_red:
            self.red_tree_stare = min(5.0, self.red_tree_stare + dt)
            self.red_tree_away = 0.0
            if self.red_tree_stare >= 3.4 and not self.red_tree_active:
                self.red_tree_active = True
                self.red_tree_lock_t = 0.0
                self.run_card_triggered = False
                self.red_tree_track = (self.red_tree_track + 1) % 2
                events['red_mode_locked'] = True
                # Trigger first distant prowling creature vocalization ~2.8s after darkness locks in!
                self.next_creature = self.age + 2.8
        elif not paused:
            # Looking away BEFORE lock-in immediately drains stare & reverts sky/world.
            # Once Dark Mode locks in, it stays PERSISTENT even while looking away or surrounded —
            # ONLY dissipating if the walker sprints very far away from the Red Tree (> 180 m)!
            self.red_tree_stare = max(0.0, self.red_tree_stare - dt * 1.9)
            if self.red_tree_active:
                self.red_tree_away += dt
                if rt_dist > 180.0:
                    self.red_tree_active = False

        if not paused:
            if self.red_tree_active:
                self.red_tree_lock_t += dt
                self.red_tree_dark = min(1.0, self.red_tree_dark + dt * 0.55)
                # Trigger fullscreen Pocket-style 'Run' card + deep sub-bass drop + woman's warning
                # STRICTLY during Night when the auroras are out (Polar Night)!
                if is_aurora_night and not self.run_card_triggered and self.red_tree_lock_t >= 1.40:
                    self.run_card_triggered = True
                    events['run_card'] = True
                # Prowling horror creature vocalizes in 3D darkness just beyond your green vision aura!
                if monsters_enabled and self.age >= self.next_creature:
                    ang = math.atan2(fx, fz) + self.rng.choice((-1.0, 1.0)) * self.rng.uniform(0.75, 2.35)
                    cdist = self.rng.uniform(17.0, 30.0)
                    cx = float(p[0]) + math.sin(ang) * cdist
                    cz = float(p[2]) + math.cos(ang) * cdist
                    cy = max(LAKE_LEVEL, float(biome_macro_height(cx, cz, biome_id))) + 1.6
                    events['creature'] = np.array([cx, cy, cz], dtype=float)
                    self.next_creature = self.age + self.rng.uniform(10.5, 17.5)
            else:
                # Partial creeping darkness during gaze (0.35s..3.4s), immediately reverting when looking away!
                stare_u = max(0.0, min(1.0, (self.red_tree_stare - 0.35) / 3.05))
                target_dark = (stare_u ** 1.25) * 0.68
                rate = 0.45 if target_dark > self.red_tree_dark else 0.72
                self.red_tree_dark += (target_dark - self.red_tree_dark) * min(1.0, dt * (2.6 if target_dark < self.red_tree_dark else 1.8))
                if abs(self.red_tree_dark - target_dark) < 0.004:
                    self.red_tree_dark = target_dark

        # ---- 1. Haunted Distant Brutalist Monolith (emerges ONLY in genuine thick whiteout / blizzard fog veil) ----
        mx, mz, mrot = self.monolith_coords[biome_id]
        fog_gate = max(float(cycle.whiteout), float(cycle.overcast) * float(cycle.ice_fog) * 1.15)
        if fog_gate > 0.48:
            self.monolith_strength = min(1.0, (fog_gate - 0.48) / 0.36)
            my = max(LAKE_LEVEL - 0.5, float(biome_macro_height(mx, mz, biome_id))) - 1.5
            self.monolith_pos = np.array([mx, my + 16.0, mz], dtype=float)
            self.monolith_inst = np.array([[mx, my, mz, 1.0, mrot, 0.0, 0.0, 0.5]], dtype='f4')
        else:
            self.monolith_strength = 0.0
            self.monolith_pos = None
            self.monolith_inst = None

        # ---- 2. Unexplained Foreign Footprints Crossing Ahead Into the Snow ----
        if self.age >= self.next_tracks and biome_id != 1:
            # Stamp 7-9 crisp boot prints 11..19 m ahead angling mysteriously off into the trees
            dist_ahead = self.rng.uniform(11.0, 18.5)
            side_off = self.rng.uniform(-5.0, 5.0)
            rx, rz = fz, -fx
            sx = float(p[0]) + fx * dist_ahead + rx * side_off
            sz = float(p[2]) + fz * dist_ahead + rz * side_off
            trail_yaw = math.atan2(fx, fz) + self.rng.choice((-1.0, 1.0)) * self.rng.uniform(0.65, 1.35)
            n_prints = self.rng.randint(7, 10)
            for k in range(n_prints):
                tx = sx + math.sin(trail_yaw) * (k * 0.78)
                tz = sz + math.cos(trail_yaw) * (k * 0.78)
                if not is_on_ice(tx, tz, biome_id):
                    self.pending_stamps.append((tx, tz, trail_yaw, k % 2, 0.45))
            self.next_tracks = self.age + self.rng.uniform(52.0, 105.0) / (0.75 + 0.5 * mood)

        # ---- 3. Peripheral Still Silhouette Between Trees (vanishes if stared at or approached) ----
        if not monsters_enabled:
            self.figure_pos = None
            self.figure_inst = None
            self.figure_stare_t = 0.0
            self.figure_life = 0.0
        elif self.figure_pos is not None:
            self.figure_life -= dt
            dv = self.figure_pos - p
            dist = math.hypot(float(dv[0]), float(dv[2]))
            dot = (float(dv[0]) * fx + float(dv[2]) * fz) / max(dist, 1e-4)
            if dot > 0.935 and not paused:
                self.figure_stare_t += dt
            else:
                self.figure_stare_t = max(0.0, self.figure_stare_t - dt * 0.5)
            # Silently gone if you stare directly at it for >0.65s, walk within 26m, or look completely away after 14s
            if self.figure_stare_t > 0.65 or dist < 26.0 or self.figure_life <= 0.0:
                if self.figure_stare_t > 0.65 or dist < 26.0:
                    if self.age >= self.next_swell:
                        events['horror_swell'] = self.figure_pos.copy()
                        self.next_swell = self.age + self.rng.uniform(48.0, 95.0)
                self.figure_pos = None
                self.figure_inst = None
                self.figure_stare_t = 0.0
                self.next_figure = self.age + self.rng.uniform(45.0, 95.0)
        elif self.age >= self.next_figure and (mood > 0.28 or biome_id in (0, 3)):
            # Spawn in peripheral vision (28..58 deg off center) at 44..60 m distance
            base_yaw = math.atan2(fx, fz)
            ang = base_yaw + self.rng.choice((-1.0, 1.0)) * self.rng.uniform(0.48, 0.98)
            dist = self.rng.uniform(44.0, 60.0)
            gx = float(p[0]) + math.sin(ang) * dist
            gz = float(p[2]) + math.cos(ang) * dist
            gy = float(biome_macro_height(gx, gz, biome_id))
            # Never spawn on open frozen lake ice center or inside the cabin
            valid = True
            if biome_id == 1 and gy < LAKE_LEVEL + 0.45:
                valid = False
            if biome_id == 3 and math.hypot(gx, gz) < 18.0:
                valid = False
            if valid:
                face_yaw = math.atan2(float(p[0]) - gx, float(p[2]) - gz)
                self.figure_pos = np.array([gx, gy + 1.1, gz], dtype=float)
                self.figure_inst = np.array([[gx, gy - 0.05, gz, 1.0, face_yaw, 0.0, 0.0, 0.5]], dtype='f4')
                self.figure_stare_t = 0.0
                self.figure_life = self.rng.uniform(16.0, 26.0)
            else:
                self.next_figure = self.age + 12.0

        # ---- 4. Rare Single Phantom Footstep Behind You Shortly After Stopping ----
        if speed > 0.85:
            self.was_walking = True
            self.still_time = 0.0
        else:
            self.still_time += dt
            if self.was_walking and 1.35 <= self.still_time <= 2.4 and self.age >= self.next_phantom_step:
                self.was_walking = False
                if not stalker_active_near:
                    # Place 11..14 m directly behind left or right ear in 3D HRTF!
                    back_ang = math.atan2(-fx, -fz) + self.rng.choice((-1.0, 1.0)) * self.rng.uniform(0.32, 0.65)
                    d_step = self.rng.uniform(11.0, 14.5)
                    px = float(p[0]) + math.sin(back_ang) * d_step
                    pz = float(p[2]) + math.cos(back_ang) * d_step
                    events['phantom_step'] = np.array([px, float(p[1]) - 1.5, pz], dtype=float)
                    self.next_phantom_step = self.age + self.rng.uniform(68.0, 130.0)

        # ---- 5. Subtle Timber Outpost Lantern Unease Flicker + Distant Passing Swell ----
        if biome_id == 3 and mood > 0.30:
            if self.flicker_left > 0.0:
                self.flicker_left = max(0.0, self.flicker_left - dt)
                # Irregular cold draft / electrical-like dip then smooth recovery
                wave = math.sin(self.age * 27.0) * math.sin(self.age * 11.3)
                self.lantern_mul = max(0.32, min(1.0, 0.66 + 0.34 * wave))
                if self.flicker_left <= 0.0:
                    self.lantern_mul = 1.0
            elif self.age >= self.next_flicker:
                self.flicker_left = self.rng.uniform(2.0, 3.2)
                self.next_flicker = self.age + self.rng.uniform(55.0, 115.0)
                if self.age >= self.next_swell:
                    ang = self.rng.uniform(0.0, math.tau)
                    events['horror_swell'] = np.array([math.cos(ang) * 32.0, float(p[1]) + 1.0, math.sin(ang) * 32.0], dtype=float)
                    self.next_swell = self.age + self.rng.uniform(55.0, 100.0)
        else:
            self.lantern_mul = 1.0

        # Occasional rare distant dread swell far across Frozen Lake fog or Whiteout
        if events['horror_swell'] is None and mood > 0.55 and self.age >= self.next_swell:
            ang = math.atan2(fx, fz) + self.rng.uniform(-1.3, 1.3)
            r = self.rng.uniform(45.0, 85.0)
            events['horror_swell'] = np.array([float(p[0]) + math.sin(ang) * r, float(p[1]) + 2.0, float(p[2]) + math.cos(ang) * r], dtype=float)
            self.next_swell = self.age + self.rng.uniform(60.0, 115.0)

        return events
