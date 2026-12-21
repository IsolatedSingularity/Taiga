"""Neutral roaming PSX horror figures (8 distinct wandering dwellers per biome, incl. 1 Scissor creature).

Normal behavior:
  - 8 dwellers (4 Killers, 3 Monsters, 1 unique towering Scissor creature) roam naturally across
    near, mid, and outer zones of each biome with biomechanical gait & quiet forward mumbling
  - Pause occasionally to look around, keeping respectful space from the walker

Red Tree Dark Mode behavior:
  - ZERO teleporting! Every dweller already scattered across the map genuinely abandons wandering
    and converges toward the player's location from its real current position
  - As they arrive, they form a staggered close staring circle around you (2.8..4.8 m), stop moving,
    turn straight toward your eyes, tilt their heads to stare, and emit 3D backward mumbling
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import random
import numpy as np
from biomes import (
    biome_macro_height,
    resolve_outpost_collision,
    spawn_view,
    LAKE_LEVEL,
)


@dataclass
class Roamer:
    model_key: str
    pos: np.ndarray
    yaw: float
    target_xz: np.ndarray
    speed: float
    walk_phase: float
    walk_amp: float
    pause_left: float
    scale: float
    archetype: str = 'killer'
    seed_phase: float = 0.0
    head_yaw: float = 0.0
    head_pitch: float = 0.0
    head_roll: float = 0.0
    staring: float = 0.0
    dark_slot_angle: float = 0.0
    dark_stop_dist: float = 3.2
    tilt_sign: float = 1.0


class RoamerDirector:
    # 8 distinct dwellers per biome: 4 Killers, 3 Monsters, and 1 unique towering Scissor creature!
    MODELS = (
        ('roam_killer1', 'killer'),
        ('roam_killer2', 'killer'),
        ('roam_monster', 'monster'),
        ('roam_killer3', 'killer'),
        ('roam_monster2', 'monster'),
        ('roam_killer4', 'killer'),
        ('roam_monster3', 'monster'),
        ('roam_scissors', 'scissors'),
    )

    def __init__(self, seed: int = 88412):
        self.base_seed = seed
        self.biome_id = -1
        self.roamers: list[Roamer] = []
        self.rng = random.Random(seed)
        self._was_dark = False
        self.nearest_dist = 999.0

    def _valid_point(self, x: float, z: float, biome_id: int, allow_close_outpost: bool = False) -> bool:
        if math.hypot(x, z) > 420.0:
            return False
        if biome_id == 1:
            h = float(biome_macro_height(x, z, 1))
            if h < LAKE_LEVEL + 0.35 and not allow_close_outpost:
                return False
        if biome_id == 3 and not allow_close_outpost:
            if math.hypot(x, z - 0.5) < 12.5:
                return False
        return True

    def _pick_waypoint(self, anchor_x: float, anchor_z: float, biome_id: int, min_r: float = 16.0, max_r: float = 52.0) -> np.ndarray:
        for _ in range(32):
            ang = self.rng.uniform(0.0, math.tau)
            r = self.rng.uniform(min_r, max_r)
            wx = anchor_x + math.sin(ang) * r
            wz = anchor_z + math.cos(ang) * r
            if self._valid_point(wx, wz, biome_id):
                return np.array([wx, wz], dtype=float)
        return np.array([anchor_x, anchor_z], dtype=float)

    def reset_biome(self, biome_id: int, scatter=None):
        self.biome_id = biome_id
        self.rng = random.Random(self.base_seed + biome_id * 997)
        self._was_dark = False
        self.nearest_dist = 999.0
        self.roamers = []

        # 8 organically distributed dwellers per biome across near (22-34m), mid (38-68m), and outer (74-112m) zones.
        # Slot 7 (last entry) is always the unique towering Scissor creature patrolling a memorable mid-range zone!
        presets = {
            0: [
                (25.0, 22.0), (-32.0, 38.0), (14.0, 56.0), (-54.0, -18.0),
                (64.0, -28.0), (-22.0, 88.0), (84.0, 58.0), (-36.0, 24.0),
            ],
            1: [
                (-34.0, -236.0), (40.0, -230.0), (-66.0, -228.0), (74.0, -242.0),
                (-104.0, -248.0), (16.0, -268.0), (108.0, -234.0), (-46.0, -250.0),
            ],
            2: [
                (-26.0, -8.0), (24.0, 26.0), (-18.0, 56.0), (54.0, -26.0),
                (-64.0, 32.0), (42.0, 86.0), (-82.0, -44.0), (36.0, 12.0),
            ],
            3: [
                (22.0, -14.0), (-28.0, -18.0), (30.0, 26.0), (-52.0, 34.0),
                (58.0, -48.0), (-44.0, -68.0), (82.0, 44.0), (-34.0, 28.0),
            ],
        }
        coords = presets.get(biome_id, presets[0])
        # Evenly staggered 8-slot flanking ring offsets & comfortable staring distances
        slot_offsets = (-0.65, 0.72, 2.35, -2.25, 1.45, -1.48, 3.05, 0.12)
        stop_dists = (2.85, 3.25, 3.65, 3.10, 3.85, 3.50, 4.15, 4.75)
        for idx, (rx, rz) in enumerate(coords):
            if biome_id == 1:
                h = float(biome_macro_height(rx, rz, 1))
                while h < LAKE_LEVEL + 0.45:
                    rz -= 2.5
                    h = float(biome_macro_height(rx, rz, 1))
            y = float(biome_macro_height(rx, rz, biome_id))
            if biome_id == 1:
                y = max(LAKE_LEVEL, y)
            p0 = np.array([rx, y, rz], dtype=float)
            if scatter is not None:
                p0[:], _, _ = scatter.canopy_and_collide(biome_id, p0, radius=0.68)
                p0[1] = float(biome_macro_height(float(p0[0]), float(p0[2]), biome_id))
                if biome_id == 1:
                    p0[1] = max(LAKE_LEVEL, p0[1])
            tgt = self._pick_waypoint(float(p0[0]), float(p0[2]), biome_id, 16.0, 44.0)
            yaw = math.atan2(float(tgt[0] - p0[0]), float(tgt[1] - p0[2]))
            mkey, arch = self.MODELS[idx % len(self.MODELS)]
            spd = self.rng.uniform(0.90, 1.12) if arch == 'scissors' else self.rng.uniform(0.98, 1.32)
            self.roamers.append(Roamer(
                model_key=mkey,
                pos=p0,
                yaw=yaw,
                target_xz=tgt,
                speed=spd,
                walk_phase=self.rng.uniform(0.0, math.tau),
                walk_amp=1.0,
                pause_left=self.rng.uniform(0.0, 3.5) if (idx % 3 == 1) else 0.0,
                scale=1.0,
                archetype=arch,
                seed_phase=self.rng.uniform(0.0, math.tau),
                dark_slot_angle=slot_offsets[idx % len(slot_offsets)],
                dark_stop_dist=stop_dists[idx % len(stop_dists)],
                tilt_sign=-1.0 if idx % 2 else 1.0,
            ))

    def _on_enter_dark_mode(self, player_pos: np.ndarray, player_yaw: float):
        """Assign 8 strictly evenly-spaced staring slots sorted by real bearing (ZERO teleporting, ZERO path crossing!)."""
        px, pz = float(player_pos[0]), float(player_pos[2])
        n = max(1, len(self.roamers))
        ordered = sorted(
            self.roamers,
            key=lambda r: math.atan2(float(r.pos[0]) - px, float(r.pos[2]) - pz),
        )
        base_ang = math.atan2(float(ordered[0].pos[0]) - px, float(ordered[0].pos[2]) - pz)
        for slot_i, r in enumerate(ordered):
            r.pause_left = 0.0
            r.dark_slot_angle = base_ang + (slot_i * math.tau / n)

    def update(
        self,
        dt: float,
        player_pos: np.ndarray,
        biome_id: int,
        ground_fn,
        scatter=None,
        dark_mode: bool = False,
        player_yaw: float = 0.0,
    ):
        if biome_id != self.biome_id or not self.roamers:
            self.reset_biome(biome_id, scatter=scatter)
        if dt <= 0.0:
            return
        px, py, pz = float(player_pos[0]), float(player_pos[1]), float(player_pos[2])

        if dark_mode and not self._was_dark:
            self._on_enter_dark_mode(player_pos, player_yaw)
        elif not dark_mode and self._was_dark:
            # Leaving Dark Mode: send creatures drifting calmly back into the woods
            for r in self.roamers:
                away = math.atan2(float(r.pos[0]) - px, float(r.pos[2]) - pz)
                r.target_xz = self._pick_waypoint(px + math.sin(away) * 26.0, pz + math.cos(away) * 26.0, biome_id, 14.0, 40.0)
                r.pause_left = self.rng.uniform(0.4, 1.5)
        self._was_dark = bool(dark_mode)

        min_dist = 999.0
        for idx, r in enumerate(self.roamers):
            to_px = px - float(r.pos[0])
            to_pz = pz - float(r.pos[2])
            pdist = math.hypot(to_px, to_pz)
            min_dist = min(min_dist, pdist)

            if dark_mode:
                # ---- RED TREE DARK MODE: converge to eerie close ring beside player, stop, & STARE ----
                slot_x = px + math.sin(r.dark_slot_angle) * r.dark_stop_dist
                slot_z = pz + math.cos(r.dark_slot_angle) * r.dark_stop_dist
                sdx = slot_x - float(r.pos[0])
                sdz = slot_z - float(r.pos[2])
                sdist = math.hypot(sdx, sdz)
                face_player_yaw = math.atan2(to_px, to_pz)

                # Stop and stare once close to player (or at assigned evenly-spaced ring slot)
                arrived = (pdist <= r.dark_stop_dist + 0.75) or (sdist <= 0.85)
                if arrived:
                    # Smoothly turn body directly toward player and stand dead still staring!
                    diff = math.atan2(math.sin(face_player_yaw - r.yaw), math.cos(face_player_yaw - r.yaw))
                    r.yaw += diff * min(1.0, dt * 4.5)
                    r.walk_amp += (0.0 - r.walk_amp) * min(1.0, dt * 6.5)
                    r.staring += (1.0 - r.staring) * min(1.0, dt * 3.5)
                else:
                    # Relentless eerie approach from wherever each creature genuinely is on the map!
                    desired_yaw = math.atan2(sdx, sdz) if pdist < 9.5 else face_player_yaw
                    diff = math.atan2(math.sin(desired_yaw - r.yaw), math.cos(desired_yaw - r.yaw))
                    r.yaw += diff * min(1.0, dt * 4.8)
                    # Distance-adaptive stalking speed: brisk stride across distant woods, slowing to an eerie creep inside your aura
                    far_boost = 1.35 * min(1.0, max(0.0, (pdist - 12.0) / 36.0))
                    base_spd = (1.65 + 0.30 * (idx % 3) + far_boost) * (0.90 if r.archetype == 'scissors' else 1.0)
                    approach_spd = base_spd * min(1.0, max(0.35, (pdist - r.dark_stop_dist) / 3.8))
                    nx = float(r.pos[0]) + math.sin(r.yaw) * approach_spd * dt
                    nz = float(r.pos[2]) + math.cos(r.yaw) * approach_spd * dt
                    min_personal = 4.10 if r.archetype == 'scissors' else 2.35
                    if math.hypot(nx - px, nz - pz) >= min_personal:
                        prev_x, prev_z = float(r.pos[0]), float(r.pos[2])
                        r.pos[0] = nx
                        r.pos[2] = nz
                        hit_dark_obs = False
                        if scatter is not None:
                            r.pos[:], _, hit_dark_obs = scatter.canopy_and_collide(biome_id, r.pos, radius=0.62 if r.archetype == 'scissors' else 0.52)
                        if biome_id == 3:
                            r.pos[:], hit_w = resolve_outpost_collision(r.pos, 3, radius=0.88)
                            hit_dark_obs = hit_dark_obs or hit_w
                        # Gentle separation between creatures so all 8 form an organic staring ring without overlapping
                        for other in self.roamers:
                            if other is r:
                                continue
                            ox = float(r.pos[0] - other.pos[0])
                            oz = float(r.pos[2] - other.pos[2])
                            od = math.hypot(ox, oz)
                            sep = 1.85 if (r.archetype == 'scissors' or other.archetype == 'scissors') else 1.48
                            if 1e-4 < od < sep:
                                push = (sep - od) * 0.5 / od
                                r.pos[0] += ox * push
                                r.pos[2] += oz * push
                        moved = math.hypot(float(r.pos[0]) - prev_x, float(r.pos[2]) - prev_z)
                        # If snagged head-on by a tree trunk or wall, smoothly sidestep tangentially around it!
                        if hit_dark_obs and moved < approach_spd * dt * 0.45:
                            side_yaw = r.yaw + r.tilt_sign * 1.15
                            r.pos[0] += math.sin(side_yaw) * approach_spd * 0.72 * dt
                            r.pos[2] += math.cos(side_yaw) * approach_spd * 0.72 * dt
                            if scatter is not None:
                                r.pos[:], _, _ = scatter.canopy_and_collide(biome_id, r.pos, radius=0.62 if r.archetype == 'scissors' else 0.52)
                            if biome_id == 3:
                                r.pos[:], _ = resolve_outpost_collision(r.pos, 3, radius=0.88)
                            moved = math.hypot(float(r.pos[0]) - prev_x, float(r.pos[2]) - prev_z)
                        r.pos[1] = float(ground_fn(float(r.pos[0]), float(r.pos[2])))
                        target_amp = min(1.0, moved / max(dt * 1.15, 1e-4))
                        r.walk_amp += (target_amp - r.walk_amp) * min(1.0, dt * 6.5)
                        r.walk_phase += (moved / (0.86 if r.archetype == 'scissors' else 0.74)) * math.pi
                        # If already close inside the staring perimeter and blocked by a tree/neighbor, settle and stare!
                        settled_behind = (pdist <= r.dark_stop_dist + 1.35) and (moved < approach_spd * dt * 0.25)
                        if settled_behind:
                            diff_f = math.atan2(math.sin(face_player_yaw - r.yaw), math.cos(face_player_yaw - r.yaw))
                            r.yaw += diff_f * min(1.0, dt * 4.5)
                            r.staring += (1.0 - r.staring) * min(1.0, dt * 3.5)
                        else:
                            r.staring += (0.45 - r.staring) * min(1.0, dt * 2.5)
                    else:
                        r.walk_amp += (0.0 - r.walk_amp) * min(1.0, dt * 6.5)
                        r.staring += (1.0 - r.staring) * min(1.0, dt * 3.5)

                # Lock head & neck gaze straight onto player's eye level with an uncanny head tilt!
                head_rel_yaw = math.atan2(math.sin(face_player_yaw - r.yaw), math.cos(face_player_yaw - r.yaw))
                eye_h = 2.05 if r.archetype == 'scissors' else 1.66
                eye_dy = py - (float(r.pos[1]) + eye_h)
                target_pitch = -math.atan2(eye_dy, max(1.2, pdist))
                target_roll = r.tilt_sign * math.radians(11.0) * r.staring
                r.head_yaw += (max(-0.85, min(0.85, head_rel_yaw)) - r.head_yaw) * min(1.0, dt * 6.0)
                r.head_pitch += (max(-0.38, min(0.38, target_pitch)) - r.head_pitch) * min(1.0, dt * 5.0)
                r.head_roll += (target_roll - r.head_roll) * min(1.0, dt * 3.0)
                continue

            # ---- NORMAL NEUTRAL WANDERING ----
            r.staring += (0.0 - r.staring) * min(1.0, dt * 3.0)
            r.head_yaw += (0.0 - r.head_yaw) * min(1.0, dt * 3.5)
            r.head_pitch += (0.0 - r.head_pitch) * min(1.0, dt * 3.5)
            r.head_roll += (0.0 - r.head_roll) * min(1.0, dt * 3.5)

            if r.pause_left > 0.0:
                r.pause_left = max(0.0, r.pause_left - dt)
                r.walk_amp += (0.0 - r.walk_amp) * min(1.0, dt * 5.0)
                continue

            dx = float(r.target_xz[0] - r.pos[0])
            dz = float(r.target_xz[1] - r.pos[2])
            dist = math.hypot(dx, dz)

            if dist < 1.8:
                r.pause_left = self.rng.uniform(3.0, 8.0)
                ax = 0.5 * (float(r.pos[0]) + px)
                az = 0.5 * (float(r.pos[2]) + pz)
                r.target_xz = self._pick_waypoint(ax, az, biome_id, 18.0, 56.0)
                continue

            desired_yaw = math.atan2(dx, dz)
            diff = math.atan2(math.sin(desired_yaw - r.yaw), math.cos(desired_yaw - r.yaw))
            r.yaw += diff * min(1.0, dt * 3.2)

            move_spd = r.speed
            if pdist < 6.5:
                away_yaw = math.atan2(float(r.pos[0]) - px, float(r.pos[2]) - pz)
                r.target_xz = self._pick_waypoint(
                    float(r.pos[0]) + math.sin(away_yaw) * 18.0,
                    float(r.pos[2]) + math.cos(away_yaw) * 18.0,
                    biome_id, 10.0, 26.0,
                )
                move_spd *= 0.8

            nx = float(r.pos[0]) + math.sin(r.yaw) * move_spd * dt
            nz = float(r.pos[2]) + math.cos(r.yaw) * move_spd * dt
            if not self._valid_point(nx, nz, biome_id):
                r.target_xz = self._pick_waypoint(float(r.pos[0]), float(r.pos[2]), biome_id, 14.0, 38.0)
                r.pause_left = self.rng.uniform(1.0, 2.5)
                continue

            prev_x, prev_z = float(r.pos[0]), float(r.pos[2])
            r.pos[0] = nx
            r.pos[2] = nz
            hit_obs = False
            if scatter is not None:
                r.pos[:], _, hit_prop = scatter.canopy_and_collide(biome_id, r.pos, radius=0.58)
                hit_obs = hit_prop
            if biome_id == 3:
                r.pos[:], hit_wall = resolve_outpost_collision(r.pos, 3, radius=0.8)
                hit_obs = hit_obs or hit_wall
            if hit_obs:
                step_moved = math.hypot(float(r.pos[0]) - prev_x, float(r.pos[2]) - prev_z)
                if step_moved < move_spd * dt * 0.25:
                    r.yaw += 0.55 * dt * 6.0
                    if self.rng.random() < dt * 1.4:
                        r.target_xz = self._pick_waypoint(float(r.pos[0]), float(r.pos[2]), biome_id, 14.0, 42.0)
            r.pos[1] = float(ground_fn(float(r.pos[0]), float(r.pos[2])))
            r.walk_amp += (1.0 - r.walk_amp) * min(1.0, dt * 6.0)
            r.walk_phase += (move_spd * dt / 0.72) * math.pi

        self.nearest_dist = min_dist
