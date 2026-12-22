"""Intelligent slow-burn stalker & roaming PSX horror figures (8 distinct dwellers per biome, incl. 1 Scissor creature).

Pre-Red-Tree behavior (pure slow-burn paranoia, ZERO jumpscares, ZERO teleporting):
  - 8 dwellers (4 Killers, 3 Monsters, 1 unique towering Scissor creature) roam organically
  - 1-2 nearby dwellers dynamically enter stalking states:
      * TRAIL: shadow behind/flanking the walker, matching pace and lingering 1-2 extra steps
        after the player stops so you hear crunching snow footsteps behind you
      * PEEK_COVER: position half-occluded behind actual spruce/pine trunks or boulders with
        head yaw/pitch/tilt actively tracking the player's eyes
      * GAZE_FREEZE: instant uncanny freeze when caught directly in the player's gaze (archetype-
        distinct hold durations), triggering a cinema sub-bass dread drop & Sarah reaction
      * BACKWALK: unsettling mind-game where the creature keeps its eyes locked dead-on at you
        while slowly stepping BACKWARDS (with reversed leg phase) behind the trees!
      * SLIP_AWAY: quietly slides laterally back into fog/cover before re-entering patrol
  - Heavy Cold Rain or Whiteout tightens stalker comfort range slightly (still never rushes you!)
  - Real stride-synced 3D snow footsteps emitted for nearby moving creatures

Red Tree Dark Mode behavior:
  - ZERO teleporting! Every dweller genuinely abandons wandering/stalking and converges from its
    real current position to an evenly-spaced staring circle (2.8..4.8 m), locking gaze with
    tilted heads and a full 3D chorus of backward mumbling.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import random
import numpy as np
from biomes import (
    biome_macro_height,
    resolve_outpost_collision,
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
    # Slow-burn stalker state machine (pre-Red-Tree)
    stalk_state: str = 'wander'       # 'wander' | 'trail' | 'peek_cover' | 'gaze_freeze' | 'backwalk' | 'slip_away'
    stalk_timer: float = 0.0
    caught_timer: float = 0.0
    reverse_walk: bool = False
    step_accum: float = 0.0
    extra_steps_left: int = 0
    stalk_cooldown: float = 0.0
    eye_lock_notified: bool = False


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
        self.pending_steps: list[tuple[np.ndarray, str]] = []
        self.eye_contact_event: tuple[int, str, float] | None = None
        self.active_stalker_near: bool = False
        self._player_was_moving: bool = False
        self._assign_timer: float = 4.0
        self.reverse_walks_started: int = 0
        self.gaze_freezes_triggered: int = 0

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

    def _pick_cover_spot(
        self,
        px: float,
        pz: float,
        fx: float,
        fz: float,
        biome_id: int,
        scatter,
        min_d: float,
        max_d: float,
        preferred_side: float = 1.0,
    ) -> np.ndarray:
        """Choose a partially-occluded peeking spot tucked beside a real tree trunk or boulder behind/flanking the player."""
        if scatter is not None and biome_id in getattr(scatter, 'data', {}):
            bdata = scatter.data[biome_id]
            parts = [bdata[k] for k in ('spruce', 'pine', 'rock', 'crag') if k in bdata and len(bdata[k]) > 0]
            if parts:
                arr = np.vstack(parts)
                dx = arr[:, 0] - px
                dz = arr[:, 2] - pz
                dist = np.hypot(dx, dz)
                dot = (dx * fx + dz * fz) / np.maximum(dist, 1e-4)
                # Prefer trees behind or flanking player (not dead-center in front!) inside stalking comfort band
                mask = (dist >= min_d) & (dist <= max_d) & (dot < 0.62)
                cand_idx = np.flatnonzero(mask)
                if len(cand_idx) > 0:
                    # Sample up to 12 candidates and pick a valid peek offset just behind the trunk edge
                    pick_pool = cand_idx if len(cand_idx) <= 12 else self.rng.sample(cand_idx.tolist(), 12)
                    self.rng.shuffle(pick_pool)
                    for ci in pick_pool:
                        tx, tz, sc = float(arr[ci, 0]), float(arr[ci, 2]), float(arr[ci, 3])
                        vx, vz = tx - px, tz - pz
                        vd = max(1e-4, math.hypot(vx, vz))
                        ux, uz = vx / vd, vz / vd
                        rx, rz = -uz * preferred_side, ux * preferred_side
                        # Tuck ~1.0m behind trunk center and ~0.58m to one edge so head/shoulder peeks out!
                        wx = tx + ux * (0.90 + 0.25 * min(1.5, sc)) + rx * (0.52 + 0.14 * min(1.5, sc))
                        wz = tz + uz * (0.90 + 0.25 * min(1.5, sc)) + rz * (0.52 + 0.14 * min(1.5, sc))
                        if self._valid_point(wx, wz, biome_id):
                            return np.array([wx, wz], dtype=float)
        # Fallback: flank/behind player within comfort band
        base_yaw = math.atan2(fx, fz)
        for _ in range(18):
            off = preferred_side * self.rng.uniform(1.15, 2.75)
            ang = base_yaw + off
            r = self.rng.uniform(min_d, max_d)
            wx = px + math.sin(ang) * r
            wz = pz + math.cos(ang) * r
            if self._valid_point(wx, wz, biome_id):
                return np.array([wx, wz], dtype=float)
        return self._pick_waypoint(px, pz, biome_id, min_d, max_d)

    def reset_biome(self, biome_id: int, scatter=None):
        self.biome_id = biome_id
        self.rng = random.Random(self.base_seed + biome_id * 997)
        self._was_dark = False
        self.nearest_dist = 999.0
        self.pending_steps.clear()
        self.eye_contact_event = None
        self.active_stalker_near = False
        self._assign_timer = 3.0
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
            r.stalk_state = 'wander'
            r.reverse_walk = False
            r.extra_steps_left = 0
            r.dark_slot_angle = base_ang + (slot_i * math.tau / n)

    def _move_roamer_step(
        self,
        r: Roamer,
        move_dx: float,
        move_dz: float,
        move_spd: float,
        dt: float,
        biome_id: int,
        ground_fn,
        scatter,
        pdist: float,
        reverse_gait: bool = False,
        allow_close_outpost: bool = False,
    ) -> float:
        """Advance roamer continuously with collision & stride-synced 3D footstep emission."""
        md = math.hypot(move_dx, move_dz)
        if md < 1e-5 or move_spd <= 1e-4:
            r.walk_amp += (0.0 - r.walk_amp) * min(1.0, dt * 6.0)
            return 0.0
        ux, uz = move_dx / md, move_dz / md
        nx = float(r.pos[0]) + ux * move_spd * dt
        nz = float(r.pos[2]) + uz * move_spd * dt
        if not self._valid_point(nx, nz, biome_id, allow_close_outpost=allow_close_outpost):
            return 0.0

        prev_x, prev_z = float(r.pos[0]), float(r.pos[2])
        r.pos[0] = nx
        r.pos[2] = nz
        hit_obs = False
        if scatter is not None:
            r.pos[:], _, hit_prop = scatter.canopy_and_collide(biome_id, r.pos, radius=0.62 if r.archetype == 'scissors' else 0.54)
            hit_obs = hit_prop
        if biome_id == 3:
            r.pos[:], hit_wall = resolve_outpost_collision(r.pos, 3, radius=0.84)
            hit_obs = hit_obs or hit_wall
        moved = math.hypot(float(r.pos[0]) - prev_x, float(r.pos[2]) - prev_z)
        if hit_obs and moved < move_spd * dt * 0.35:
            # Tangential sidestep around tree/rock so stalkers navigate organically around trunks
            sx, sz = -uz * r.tilt_sign, ux * r.tilt_sign
            r.pos[0] += sx * move_spd * 0.68 * dt
            r.pos[2] += sz * move_spd * 0.68 * dt
            if scatter is not None:
                r.pos[:], _, _ = scatter.canopy_and_collide(biome_id, r.pos, radius=0.62 if r.archetype == 'scissors' else 0.54)
            if biome_id == 3:
                r.pos[:], _ = resolve_outpost_collision(r.pos, 3, radius=0.84)
            moved = math.hypot(float(r.pos[0]) - prev_x, float(r.pos[2]) - prev_z)

        r.pos[1] = float(ground_fn(float(r.pos[0]), float(r.pos[2])))
        target_amp = min(1.0, moved / max(dt * 1.05, 1e-4))
        r.walk_amp += (target_amp - r.walk_amp) * min(1.0, dt * 6.5)
        stride = 0.86 if r.archetype == 'scissors' else 0.74
        phase_delta = (moved / stride) * math.pi
        r.walk_phase += -phase_delta if reverse_gait else phase_delta

        # Stride-synced 3D snow footsteps for nearby dwellers (audible within 34 m!)
        r.step_accum += moved
        if r.step_accum >= stride:
            r.step_accum %= stride
            if pdist < 34.0:
                self.pending_steps.append((r.pos.copy(), r.archetype))
            if r.extra_steps_left > 0:
                r.extra_steps_left -= 1
        return moved

    def _aim_head_at_player(self, r: Roamer, py: float, pdist: float, face_player_yaw: float, dt: float, stare_target: float, tilt_deg: float = 10.5):
        r.staring += (stare_target - r.staring) * min(1.0, dt * 4.0)
        head_rel_yaw = math.atan2(math.sin(face_player_yaw - r.yaw), math.cos(face_player_yaw - r.yaw))
        eye_h = 2.05 if r.archetype == 'scissors' else 1.66
        eye_dy = py - (float(r.pos[1]) + eye_h)
        target_pitch = -math.atan2(eye_dy, max(1.2, pdist))
        target_roll = r.tilt_sign * math.radians(tilt_deg) * r.staring
        r.head_yaw += (max(-0.92, min(0.92, head_rel_yaw)) - r.head_yaw) * min(1.0, dt * 6.0)
        r.head_pitch += (max(-0.38, min(0.38, target_pitch)) - r.head_pitch) * min(1.0, dt * 5.0)
        r.head_roll += (target_roll - r.head_roll) * min(1.0, dt * 3.5)

    def update(
        self,
        dt: float,
        player_pos: np.ndarray,
        biome_id: int,
        ground_fn,
        scatter=None,
        dark_mode: bool = False,
        player_yaw: float = 0.0,
        player_forward: np.ndarray | None = None,
        player_speed: float = 0.0,
        weather_cover: float = 0.0,
    ):
        if biome_id != self.biome_id or not self.roamers:
            self.reset_biome(biome_id, scatter=scatter)
        self.eye_contact_event = None
        if dt <= 0.0:
            return
        px, py, pz = float(player_pos[0]), float(player_pos[1]), float(player_pos[2])

        if player_forward is not None:
            fx, fz = float(player_forward[0]), float(player_forward[2])
            fn = math.hypot(fx, fz)
            if fn > 1e-5:
                fx /= fn
                fz /= fn
            else:
                fx, fz = math.sin(player_yaw), math.cos(player_yaw)
        else:
            fx, fz = math.sin(player_yaw), math.cos(player_yaw)

        just_stopped = self._player_was_moving and (player_speed < 0.35)
        self._player_was_moving = player_speed > 0.75

        if dark_mode and not self._was_dark:
            self._on_enter_dark_mode(player_pos, player_yaw)
        elif not dark_mode and self._was_dark:
            # Leaving Dark Mode: send creatures drifting calmly back into the woods
            for r in self.roamers:
                away = math.atan2(float(r.pos[0]) - px, float(r.pos[2]) - pz)
                r.target_xz = self._pick_waypoint(px + math.sin(away) * 26.0, pz + math.cos(away) * 26.0, biome_id, 14.0, 40.0)
                r.pause_left = self.rng.uniform(0.4, 1.5)
                r.stalk_state = 'wander'
                r.reverse_walk = False
        self._was_dark = bool(dark_mode)

        # Rain/Whiteout boldness: poor visibility & louder storm tighten stalker comfort band slightly (still slow-burn!)
        cov = max(0.0, min(1.0, float(weather_cover)))
        stalk_min_d = 15.5 - cov * 3.8   # 15.5m clear -> 11.7m heavy rain/whiteout
        stalk_max_d = 31.0 - cov * 6.5   # 31.0m clear -> 24.5m heavy rain/whiteout

        # Dynamic pre-Red-Tree stalker assignment: keep 1-2 nearby off-angle dwellers quietly stalking
        if not dark_mode:
            self._assign_timer -= dt
            active_stalkers = [r for r in self.roamers if r.stalk_state != 'wander']
            if self._assign_timer <= 0.0 and len(active_stalkers) < 2:
                self._assign_timer = self.rng.uniform(4.5, 9.0)
                cands = []
                for idx, r in enumerate(self.roamers):
                    if r.stalk_state != 'wander' or r.stalk_cooldown > 0.0:
                        continue
                    dx_p = float(r.pos[0]) - px
                    dz_p = float(r.pos[2]) - pz
                    d_p = math.hypot(dx_p, dz_p)
                    v_dot = (dx_p * fx + dz_p * fz) / max(d_p, 1e-4)
                    # Only promote dwellers outside direct center view (never abruptly switches while staring at them!)
                    if 13.0 <= d_p <= 64.0 and v_dot < 0.72:
                        # Prefer closer dwellers and slightly favor the memorable Scissor creature when in range
                        score = d_p - (6.0 if r.archetype == 'scissors' else 0.0)
                        cands.append((score, idx, r))
                cands.sort(key=lambda it: it[0])
                for _, _, chosen in cands[: max(0, 2 - len(active_stalkers))]:
                    chosen.stalk_state = 'trail'
                    chosen.stalk_timer = self.rng.uniform(16.0, 28.0)
                    chosen.pause_left = 0.0
                    chosen.caught_timer = 0.0
                    chosen.eye_lock_notified = False
                    chosen.reverse_walk = self.rng.random() < 0.16
                    if chosen.reverse_walk:
                        self.reverse_walks_started += 1
                    chosen.target_xz = self._pick_cover_spot(
                        px, pz, fx, fz, biome_id, scatter, stalk_min_d, stalk_max_d, preferred_side=chosen.tilt_sign,
                    )

        min_dist = 999.0
        stalker_near = False
        for idx, r in enumerate(self.roamers):
            to_px = px - float(r.pos[0])
            to_pz = pz - float(r.pos[2])
            pdist = math.hypot(to_px, to_pz)
            min_dist = min(min_dist, pdist)
            face_player_yaw = math.atan2(to_px, to_pz)
            # Dot product of player's forward look vector toward this roamer (+1 = dead-center in front)
            view_dot = (-to_px * fx - to_pz * fz) / max(pdist, 1e-4)

            if dark_mode:
                # ---- RED TREE DARK MODE: converge to eerie close ring beside player, stop, & STARE ----
                slot_x = px + math.sin(r.dark_slot_angle) * r.dark_stop_dist
                slot_z = pz + math.cos(r.dark_slot_angle) * r.dark_stop_dist
                sdx = slot_x - float(r.pos[0])
                sdz = slot_z - float(r.pos[2])
                sdist = math.hypot(sdx, sdz)

                arrived = (pdist <= r.dark_stop_dist + 0.75) or (sdist <= 0.85)
                if arrived:
                    diff = math.atan2(math.sin(face_player_yaw - r.yaw), math.cos(face_player_yaw - r.yaw))
                    r.yaw += diff * min(1.0, dt * 4.5)
                    r.walk_amp += (0.0 - r.walk_amp) * min(1.0, dt * 6.5)
                    r.staring += (1.0 - r.staring) * min(1.0, dt * 3.5)
                else:
                    desired_yaw = math.atan2(sdx, sdz) if pdist < 9.5 else face_player_yaw
                    diff = math.atan2(math.sin(desired_yaw - r.yaw), math.cos(desired_yaw - r.yaw))
                    r.yaw += diff * min(1.0, dt * 4.8)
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
                        stride = 0.86 if r.archetype == 'scissors' else 0.74
                        r.walk_phase += (moved / stride) * math.pi
                        r.step_accum += moved
                        if r.step_accum >= stride:
                            r.step_accum %= stride
                            if pdist < 28.0:
                                self.pending_steps.append((r.pos.copy(), r.archetype))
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

                self._aim_head_at_player(r, py, pdist, face_player_yaw, dt, stare_target=r.staring, tilt_deg=11.0)
                continue

            # ---- PRE-RED-TREE INTELLIGENT STALKER & SLOW-BURN PARANOIA ----
            if r.stalk_cooldown > 0.0:
                r.stalk_cooldown = max(0.0, r.stalk_cooldown - dt)

            # Track direct player eye-contact onto this creature (used by stalking states)
            player_looking = (view_dot > 0.88) and (pdist <= 35.0)
            if player_looking:
                r.caught_timer += dt
            else:
                r.caught_timer = max(0.0, r.caught_timer - dt * 1.6)

            if r.stalk_state != 'wander':
                if pdist < 26.0:
                    stalker_near = True
                r.stalk_timer -= dt

                # Trigger instant GAZE_FREEZE when caught directly in the player's view during trail or peek_cover!
                if r.stalk_state in ('trail', 'peek_cover') and r.caught_timer >= 0.18:
                    r.stalk_state = 'gaze_freeze'
                    r.reverse_walk = False
                    if r.archetype == 'scissors':
                        r.stalk_timer = self.rng.uniform(2.8, 4.2)
                    elif r.archetype == 'monster':
                        r.stalk_timer = self.rng.uniform(1.4, 2.3)
                    else:
                        r.stalk_timer = self.rng.uniform(1.9, 3.1)
                    self.gaze_freezes_triggered += 1
                    if not r.eye_lock_notified and pdist <= 32.0:
                        r.eye_lock_notified = True
                        self.eye_contact_event = (idx, r.archetype, pdist)

                # Safety personal boundary (pure slow-burn paranoia — NEVER rushes into melee!)
                if pdist < max(9.5, stalk_min_d - 2.0) and r.stalk_state in ('trail', 'peek_cover'):
                    r.stalk_state = 'backwalk' if self.rng.random() < 0.55 else 'slip_away'
                    r.reverse_walk = (r.stalk_state == 'backwalk')
                    if r.reverse_walk:
                        self.reverse_walks_started += 1
                    r.stalk_timer = self.rng.uniform(4.0, 6.5)

                if r.stalk_state == 'trail':
                    # If the player suddenly stops while we're trailing behind them, take 1-2 eerie extra crunching steps then freeze!
                    if just_stopped and view_dot < 0.20 and pdist < 28.0 and r.extra_steps_left == 0:
                        r.extra_steps_left = self.rng.randint(1, 2)
                        r.pause_left = 0.0

                    dx = float(r.target_xz[0] - r.pos[0])
                    dz = float(r.target_xz[1] - r.pos[2])
                    tdist = math.hypot(dx, dz)

                    if pdist > 68.0 or r.stalk_timer <= 0.0:
                        r.stalk_state = 'wander'
                        r.reverse_walk = False
                        r.stalk_cooldown = self.rng.uniform(12.0, 24.0)
                    elif tdist < 1.5 or (not self._player_was_moving and r.extra_steps_left == 0 and pdist <= stalk_max_d and view_dot < 0.30):
                        # Arrived behind tree cover — transition to quiet peeking!
                        r.stalk_state = 'peek_cover'
                        r.reverse_walk = False
                        r.stalk_timer = self.rng.uniform(6.0, 12.5)
                        r.walk_amp += (0.0 - r.walk_amp) * min(1.0, dt * 6.0)
                    else:
                        # If cover spot drifted too far from moving player, pick a fresh flanking tree
                        tgt_to_p = math.hypot(float(r.target_xz[0]) - px, float(r.target_xz[1]) - pz)
                        if tgt_to_p > stalk_max_d + 10.0 or tgt_to_p < stalk_min_d - 2.5:
                            r.target_xz = self._pick_cover_spot(
                                px, pz, fx, fz, biome_id, scatter, stalk_min_d, stalk_max_d, preferred_side=r.tilt_sign,
                            )
                            dx = float(r.target_xz[0] - r.pos[0])
                            dz = float(r.target_xz[1] - r.pos[2])
                        desired_yaw = math.atan2(dx, dz)
                        diff = math.atan2(math.sin(desired_yaw - r.yaw), math.cos(desired_yaw - r.yaw))
                        r.yaw += diff * min(1.0, dt * 3.8)
                        # Quietly match or slightly trail player's walking pace
                        trail_spd = max(0.88, min(1.55, max(r.speed, player_speed * 0.82)))
                        self._move_roamer_step(
                            r, dx, dz, trail_spd, dt, biome_id, ground_fn, scatter, pdist, reverse_gait=r.reverse_walk,
                        )
                        # Glance sideways toward the player while moving from tree to tree!
                        self._aim_head_at_player(r, py, pdist, face_player_yaw, dt, stare_target=0.55, tilt_deg=6.0)
                    continue

                elif r.stalk_state == 'peek_cover':
                    # Body stays slightly angled behind the trunk while head leans & tracks player's eyes!
                    peek_body_yaw = face_player_yaw + r.tilt_sign * 0.42
                    diff = math.atan2(math.sin(peek_body_yaw - r.yaw), math.cos(peek_body_yaw - r.yaw))
                    r.yaw += diff * min(1.0, dt * 2.8)
                    r.walk_amp += (0.0 - r.walk_amp) * min(1.0, dt * 6.5)
                    self._aim_head_at_player(r, py, pdist, face_player_yaw, dt, stare_target=0.82, tilt_deg=11.5)
                    if r.stalk_timer <= 0.0 or pdist > stalk_max_d + 8.0:
                        if pdist < 56.0 and self.rng.random() < 0.65:
                            r.stalk_state = 'trail'
                            r.stalk_timer = self.rng.uniform(14.0, 24.0)
                            r.tilt_sign = -r.tilt_sign if self.rng.random() < 0.45 else r.tilt_sign
                            r.target_xz = self._pick_cover_spot(
                                px, pz, fx, fz, biome_id, scatter, stalk_min_d, stalk_max_d, preferred_side=r.tilt_sign,
                            )
                        else:
                            r.stalk_state = 'slip_away'
                            r.stalk_timer = self.rng.uniform(4.5, 7.5)
                    continue

                elif r.stalk_state == 'gaze_freeze':
                    # Dead-still frozen stare when caught looking!
                    r.walk_amp += (0.0 - r.walk_amp) * min(1.0, dt * 10.0)
                    self._aim_head_at_player(r, py, pdist, face_player_yaw, dt, stare_target=0.95, tilt_deg=12.5)
                    # If the player looks away while frozen, seize the moment to slip to new flank cover!
                    if not player_looking and r.caught_timer <= 0.02 and r.stalk_timer < 1.8:
                        r.stalk_state = 'trail'
                        r.stalk_timer = self.rng.uniform(12.0, 20.0)
                        r.eye_lock_notified = False
                        r.target_xz = self._pick_cover_spot(
                            px, pz, fx, fz, biome_id, scatter, stalk_min_d, stalk_max_d, preferred_side=-r.tilt_sign,
                        )
                    elif r.stalk_timer <= 0.0:
                        # 52% chance: uncanny BACKWALK retreat (eyes locked straight onto you while stepping backwards into trees!)
                        if self.rng.random() < 0.52:
                            r.stalk_state = 'backwalk'
                            r.reverse_walk = True
                            self.reverse_walks_started += 1
                            r.stalk_timer = self.rng.uniform(4.2, 7.2)
                        else:
                            r.stalk_state = 'slip_away'
                            r.reverse_walk = False
                            r.stalk_timer = self.rng.uniform(5.0, 8.5)
                    continue

                elif r.stalk_state == 'backwalk':
                    # Uncanny mind-game: body & tilted eyes stay LOCKED directly on you while stepping BACKWARDS into the pines!
                    diff = math.atan2(math.sin(face_player_yaw - r.yaw), math.cos(face_player_yaw - r.yaw))
                    r.yaw += diff * min(1.0, dt * 5.0)
                    away_yaw = face_player_yaw + math.pi + r.tilt_sign * 0.48
                    bx = math.sin(away_yaw)
                    bz = math.cos(away_yaw)
                    bw_spd = r.speed * (0.72 if r.archetype == 'scissors' else 0.80)
                    self._move_roamer_step(
                        r, bx, bz, bw_spd, dt, biome_id, ground_fn, scatter, pdist, reverse_gait=True,
                    )
                    self._aim_head_at_player(r, py, pdist, face_player_yaw, dt, stare_target=0.90, tilt_deg=13.0)
                    if r.stalk_timer <= 0.0 or pdist > 44.0:
                        r.stalk_state = 'wander'
                        r.reverse_walk = False
                        r.stalk_cooldown = self.rng.uniform(14.0, 26.0)
                        r.target_xz = self._pick_waypoint(float(r.pos[0]) + bx * 18.0, float(r.pos[2]) + bz * 18.0, biome_id, 14.0, 38.0)
                    continue

                elif r.stalk_state == 'slip_away':
                    # Smooth lateral fade behind nearby trees/fog back into wandering
                    slip_yaw = face_player_yaw + math.pi + r.tilt_sign * 0.92
                    sx, sz = math.sin(slip_yaw), math.cos(slip_yaw)
                    diff = math.atan2(math.sin(slip_yaw - r.yaw), math.cos(slip_yaw - r.yaw))
                    r.yaw += diff * min(1.0, dt * 3.8)
                    self._move_roamer_step(
                        r, sx, sz, r.speed * 1.05, dt, biome_id, ground_fn, scatter, pdist, reverse_gait=False,
                    )
                    # Keep glancing back over shoulder while slipping into fog!
                    self._aim_head_at_player(r, py, pdist, face_player_yaw, dt, stare_target=0.45, tilt_deg=6.0)
                    if r.stalk_timer <= 0.0 or pdist > 44.0:
                        r.stalk_state = 'wander'
                        r.reverse_walk = False
                        r.stalk_cooldown = self.rng.uniform(14.0, 26.0)
                        r.target_xz = self._pick_waypoint(float(r.pos[0]) + sx * 18.0, float(r.pos[2]) + sz * 18.0, biome_id, 16.0, 42.0)
                    continue

            # ---- NORMAL NEUTRAL WANDERING (with subtle occasional uncanny head glance or brief reverse-gait!) ----
            r.staring += (0.0 - r.staring) * min(1.0, dt * 3.0)
            if pdist < 28.0 and view_dot > 0.55:
                # Subtle unsettling glance when you happen to cross paths in the woods
                head_rel = math.atan2(math.sin(face_player_yaw - r.yaw), math.cos(face_player_yaw - r.yaw))
                r.head_yaw += (max(-0.55, min(0.55, head_rel * 0.65)) - r.head_yaw) * min(1.0, dt * 3.0)
            else:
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
                r.pause_left = self.rng.uniform(3.0, 7.5)
                ax = 0.5 * (float(r.pos[0]) + px)
                az = 0.5 * (float(r.pos[2]) + pz)
                r.target_xz = self._pick_waypoint(ax, az, biome_id, 18.0, 56.0)
                # Occasional brief inverted-gait walk on next wander leg (~14% chance!) to mess with your head
                r.reverse_walk = self.rng.random() < 0.14
                if r.reverse_walk:
                    self.reverse_walks_started += 1
                continue

            desired_yaw = math.atan2(dx, dz)
            diff = math.atan2(math.sin(desired_yaw - r.yaw), math.cos(desired_yaw - r.yaw))
            r.yaw += diff * min(1.0, dt * 3.2)

            move_spd = r.speed
            if pdist < 8.5:
                away_yaw = math.atan2(float(r.pos[0]) - px, float(r.pos[2]) - pz)
                r.target_xz = self._pick_waypoint(
                    float(r.pos[0]) + math.sin(away_yaw) * 18.0,
                    float(r.pos[2]) + math.cos(away_yaw) * 18.0,
                    biome_id, 10.0, 26.0,
                )
                move_spd *= 0.85

            moved = self._move_roamer_step(
                r, math.sin(r.yaw), math.cos(r.yaw), move_spd, dt, biome_id, ground_fn, scatter, pdist, reverse_gait=r.reverse_walk,
            )
            if moved < move_spd * dt * 0.22:
                r.yaw += 0.55 * dt * 6.0
                if self.rng.random() < dt * 1.4:
                    r.target_xz = self._pick_waypoint(float(r.pos[0]), float(r.pos[2]), biome_id, 14.0, 42.0)

        self.nearest_dist = min_dist
        self.active_stalker_near = stalker_near

