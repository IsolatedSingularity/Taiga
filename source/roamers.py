"""Intelligent slow-burn stalker & roaming PSX horror figures (4 fixed dwellers per biome, incl. 1.32x Apex Scissor).

Pre-Red-Tree behavior (true psychological stalker AI, ZERO jumpscares, ZERO teleporting):
  - Fixed cast of 4 dwellers spread across all 4 quadrants of the map (1 Killer, 2 Monsters,
    1 faster/smarter towering 1.32x Apex Scissor predator whose teeth chatter continuously).
    Each biome draws a distinct quartet from the 8 baked models so every dweller appears in-game.
  - 1-2 nearby/flanking dwellers actively stalk with predictive path intelligence:
      * INTERCEPT_COVER / TRAIL: predicts player trajectory and uses fast unseen relocation (strictly
        when outside player FOV) to get AHEAD behind real spruce/pine trunks or boulders!
      * PEEK_COVER: hides directly behind a real trunk, extends lateral torso/neck `peek_lean` out
        around the bark edge with a grotesque broken-neck head tilt (42-56 deg), subtly orbits the
        back side of the trunk if the player strafes around, and eerily retracts behind bark when spotted!
      * GAZE_FREEZE: instant uncanny dead-still freeze when caught in direct gaze
      * BACKWALK: unsettling mind-game stepping BACKWARDS with reversed leg gait while staring dead-on
      * SLIP_AWAY: slides laterally into fog/timber cover before re-entering patrol
  - Apex Scissor Creature (1.32x scale): proactively hunts biome chokepoints (Timber Outpost doorway,
    Frozen Lake dock, Alpine Ridge spine, Red Tree perimeter), intercepts ahead, emits blade-synced
    metallic shear snaps and relentless 3D skeletal teeth chattering!

Red Tree Dark Mode behavior (persistent until sprinting >180m from Red Tree):
  - ZERO teleporting! All 4 abandon stalking and converge continuously from real positions to an
    evenly-spaced staring circle (3.45..4.70 m), hold a tense staring beat, then agonizingly INCH
    INWARD even slower (slower when stared straight at!) down to suffocating personal space
    (1.72..1.98 m, Scissor 2.55 m) with grotesque broken-neck tilts and violent intermittent
    Silent Hill / Jacob's Ladder head-shaking bursts!
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import random
import numpy as np
from biomes import (
    biome_macro_height,
    red_tree_world_pos,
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
    peek_lean: float = 0.0
    head_shake: float = 0.0
    dark_slot_angle: float = 0.0
    dark_stop_dist: float = 3.6
    dark_min_dist: float = 1.75
    dark_inch_radius: float = 3.6
    dark_hold_t: float = 0.0
    tilt_sign: float = 1.0
    broken_tilt_deg: float = 46.0
    # Dark Mode Silent Hill head-shake burst state (strictly 0.0 outside Dark Mode!)
    shake_prone: bool = False
    shake_burst_t: float = 0.0
    shake_cd: float = 3.0
    # Scissor blade-snap continuous phase + skeletal teeth-chatter timer
    shear_phase: float = 0.0
    next_chatter_t: float = 6.0
    # Slow-burn stalker state machine (pre-Red-Tree)
    stalk_state: str = 'wander'       # 'wander' | 'trail' | 'peek_cover' | 'retract_cover' | 'gaze_freeze' | 'backwalk' | 'slip_away'
    stalk_timer: float = 0.0
    caught_timer: float = 0.0
    reverse_walk: bool = False
    step_accum: float = 0.0
    extra_steps_left: int = 0
    stalk_cooldown: float = 0.0
    eye_lock_notified: bool = False
    cover_trunk_xz: np.ndarray | None = None
    cover_trunk_r: float = 0.55


class RoamerDirector:
    # Fixed cast of 4 distinct dwellers spread wide across the full map (1 Killer, 2 Monsters, 1 towering 1.32x Apex Scissor!)
    # Each biome showcases a distinct quartet from the 8 baked models so every character appears in-game.
    MODELS = (
        ('roam_killer1', 'killer'),
        ('roam_monster', 'monster'),
        ('roam_monster2', 'monster'),
        ('roam_scissors', 'scissors'),
    )
    BIOME_MODELS = {
        0: (('roam_killer1', 'killer'), ('roam_monster', 'monster'), ('roam_monster2', 'monster'), ('roam_scissors', 'scissors')),
        1: (('roam_killer2', 'killer'), ('roam_monster2', 'monster'), ('roam_monster3', 'monster'), ('roam_scissors', 'scissors')),
        2: (('roam_killer3', 'killer'), ('roam_monster', 'monster'), ('roam_monster3', 'monster'), ('roam_scissors', 'scissors')),
        3: (('roam_killer4', 'killer'), ('roam_monster', 'monster'), ('roam_monster2', 'monster'), ('roam_scissors', 'scissors')),
    }

    def __init__(self, seed: int = 88412):
        self.base_seed = seed
        self.biome_id = -1
        self.roamers: list[Roamer] = []
        self.rng = random.Random(seed)
        self._was_dark = False
        self.nearest_dist = 999.0
        self.pending_steps: list[tuple[np.ndarray, str]] = []
        self.pending_shears: list[tuple[np.ndarray, bool]] = []
        self.pending_chatter: list[tuple[np.ndarray, str]] = []
        self.eye_contact_event: tuple[int, str, float] | None = None
        self.active_stalker_near: bool = False
        self._player_was_moving: bool = False
        self._prev_player_xz: np.ndarray | None = None
        self._player_vel_xz: np.ndarray = np.zeros(2, dtype=float)
        self._assign_timer: float = 2.5
        self.reverse_walks_started: int = 0
        self.gaze_freezes_triggered: int = 0
        self.peeks_started: int = 0
        self.age: float = 0.0

    def _valid_point(self, x: float, z: float, biome_id: int, allow_close_outpost: bool = False) -> bool:
        if math.hypot(x, z) > 420.0:
            return False
        if biome_id == 1:
            h = float(biome_macro_height(x, z, 1))
            if h < LAKE_LEVEL + 0.35 and not allow_close_outpost:
                return False
        if biome_id == 3 and not allow_close_outpost:
            if math.hypot(x, z - 0.5) < 11.2:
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

    def _pick_intercept_cover_spot(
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
        ahead_bias: bool = True,
        archetype: str = 'killer',
    ) -> tuple[np.ndarray, np.ndarray | None, float]:
        """Choose an intelligent occlusion ambush behind a real tree trunk or rock AHEAD/PERIPHERAL to the player's path.

        Returns `(target_xz, cover_trunk_xz_or_None, cover_trunk_radius)`.
        """
        # Predict where the player is heading in ~7.5s so stalkers genuinely intercept AHEAD!
        vx, vz = float(self._player_vel_xz[0]), float(self._player_vel_xz[1])
        v_spd = math.hypot(vx, vz)
        lead_x = px + (vx * 7.5 if v_spd > 0.45 else fx * 12.0)
        lead_z = pz + (vz * 7.5 if v_spd > 0.45 else fz * 12.0)

        # Apex Scissor creature prioritizes biome chokepoints when player approaches them!
        if archetype == 'scissors' and ahead_bias:
            rt = red_tree_world_pos(biome_id)
            chokepoints: list[tuple[float, float]] = [(float(rt[0]), float(rt[2]))]
            if biome_id == 3:
                chokepoints.append((preferred_side * 7.5, 14.5))   # Outpost doorway approach treeline
                chokepoints.append((preferred_side * 12.0, -14.0))
            elif biome_id == 1:
                chokepoints.append((11.0 + preferred_side * 9.0, -224.0))  # Frozen Lake wooden dock shore
            elif biome_id == 2:
                chokepoints.append((math.sin(lead_z * 0.0055) * 65.0 + preferred_side * 10.0, lead_z))
            for cx, cz in chokepoints:
                dc = math.hypot(cx - px, cz - pz)
                if min_d <= dc <= max_d + 14.0:
                    lead_x = 0.60 * cx + 0.40 * lead_x
                    lead_z = 0.60 * cz + 0.40 * lead_z
                    break

        if scatter is not None and biome_id in getattr(scatter, 'data', {}):
            bdata = scatter.data[biome_id]
            parts = [bdata[k] for k in ('spruce', 'pine', 'rock', 'crag') if k in bdata and len(bdata[k]) > 0]
            if parts:
                arr = np.vstack(parts)
                dx = arr[:, 0] - px
                dz = arr[:, 2] - pz
                dist = np.hypot(dx, dz)
                dot = (dx * fx + dz * fz) / np.maximum(dist, 1e-4)
                if ahead_bias:
                    # Peripheral-ahead ambush arc (18..78 deg off look vector) so you notice them peeking as you walk up!
                    mask = (dist >= min_d) & (dist <= max_d) & (dot >= 0.05) & (dot <= 0.88)
                    if not np.any(mask):
                        mask = (dist >= min_d) & (dist <= max_d + 8.0) & (dot < 0.88)
                else:
                    # Flanking or trailing behind player
                    mask = (dist >= min_d) & (dist <= max_d) & (dot < 0.58)
                cand_idx = np.flatnonzero(mask)
                if len(cand_idx) > 0:
                    # Score candidates by proximity to predicted intercept point AND clean trunk thickness
                    scored = []
                    sample_pool = cand_idx if len(cand_idx) <= 24 else self.rng.sample(cand_idx.tolist(), 24)
                    for ci in sample_pool:
                        tx, tz, sc = float(arr[ci, 0]), float(arr[ci, 2]), float(arr[ci, 3])
                        d_lead = math.hypot(tx - lead_x, tz - lead_z)
                        # Slightly prefer solid thick trunks (sc >= 0.85) for convincing occlusion
                        score = d_lead - min(1.8, sc) * 3.5 + self.rng.uniform(0.0, 4.0)
                        scored.append((score, tx, tz, sc))
                    scored.sort(key=lambda it: it[0])
                    for _, tx, tz, sc in scored[:8]:
                        vx_t, vz_t = tx - px, tz - pz
                        vd = max(1e-4, math.hypot(vx_t, vz_t))
                        ux, uz = vx_t / vd, vz_t / vd
                        tr_r = 0.42 + 0.22 * min(1.6, sc)
                        # Stand directly behind the trunk center along player->trunk ray; `peek_lean` leans upper body out!
                        back_d = tr_r + (0.72 if archetype == 'scissors' else 0.58)
                        wx = tx + ux * back_d
                        wz = tz + uz * back_d
                        if self._valid_point(wx, wz, biome_id):
                            return np.array([wx, wz], dtype=float), np.array([tx, tz], dtype=float), tr_r

        # Fallback: peripheral-ahead or flanking spot within comfort band
        base_yaw = math.atan2(fx, fz)
        for _ in range(18):
            off = preferred_side * (self.rng.uniform(0.45, 1.35) if ahead_bias else self.rng.uniform(1.25, 2.75))
            ang = base_yaw + off
            r = self.rng.uniform(min_d, max_d)
            wx = px + math.sin(ang) * r
            wz = pz + math.cos(ang) * r
            if self._valid_point(wx, wz, biome_id):
                return np.array([wx, wz], dtype=float), None, 0.55
        return self._pick_waypoint(px, pz, biome_id, min_d, max_d), None, 0.55

    def reset_biome(self, biome_id: int, scatter=None):
        self.biome_id = biome_id
        self.rng = random.Random(self.base_seed + biome_id * 997)
        self._was_dark = False
        self.nearest_dist = 999.0
        self.pending_steps.clear()
        self.pending_shears.clear()
        self.pending_chatter.clear()
        self.eye_contact_event = None
        self.active_stalker_near = False
        self._prev_player_xz = None
        self._player_vel_xz[:] = 0.0
        self._assign_timer = 1.6
        self.roamers = []

        # Fixed 4 dwellers spread wide across all 4 quadrants of the full map (~68..215m from spawn)
        # so the player can explore & study weather freely without monsters crowding spawn!
        # Slot 3 (last entry) is ALWAYS the faster, smarter towering 1.32x Apex Scissor predator!
        presets = {
            0: [
                (88.0, 62.0), (-108.0, 92.0), (122.0, -138.0), (-58.0, 18.0),
            ],
            1: [
                (-124.0, -242.0), (138.0, -236.0), (-82.0, 196.0), (74.0, -248.0),
            ],
            2: [
                (-94.0, 44.0), (110.0, 86.0), (-106.0, -148.0), (66.0, -82.0),
            ],
            3: [
                (92.0, -68.0), (-106.0, -76.0), (114.0, 122.0), (-68.0, 74.0),
            ],
        }
        coords = presets.get(biome_id, presets[0])
        cast = self.BIOME_MODELS.get(biome_id, self.MODELS)
        slot_offsets = (-0.75, 0.85, 2.45, -2.15)
        stop_dists = (3.45, 3.85, 4.10, 4.70)
        min_dists = (1.72, 1.88, 1.98, 2.55)
        for idx, (rx, rz) in enumerate(coords):
            if biome_id == 1:
                h = float(biome_macro_height(rx, rz, 1))
                while h < LAKE_LEVEL + 0.45:
                    rz -= 2.5 if rz < 0.0 else -2.5
                    h = float(biome_macro_height(rx, rz, 1))
            y = float(biome_macro_height(rx, rz, biome_id))
            if biome_id == 1:
                y = max(LAKE_LEVEL, y)
            p0 = np.array([rx, y, rz], dtype=float)
            mkey, arch = cast[idx % len(cast)]
            is_sc = (arch == 'scissors')
            if scatter is not None:
                p0[:], _, _ = scatter.canopy_and_collide(biome_id, p0, radius=0.76 if is_sc else 0.64)
                p0[1] = float(biome_macro_height(float(p0[0]), float(p0[2]), biome_id))
                if biome_id == 1:
                    p0[1] = max(LAKE_LEVEL, p0[1])
            tgt = self._pick_waypoint(float(p0[0]), float(p0[2]), biome_id, 24.0, 72.0)
            yaw = math.atan2(float(tgt[0] - p0[0]), float(tgt[1] - p0[2]))
            # Apex Scissor is noticeably faster & more relentless than the other creatures!
            spd = self.rng.uniform(1.48, 1.68) if is_sc else self.rng.uniform(0.92, 1.18)
            shake_prone = (arch == 'monster') or is_sc
            self.roamers.append(Roamer(
                model_key=mkey,
                pos=p0,
                yaw=yaw,
                target_xz=tgt,
                speed=spd,
                walk_phase=self.rng.uniform(0.0, math.tau),
                walk_amp=1.0,
                pause_left=self.rng.uniform(0.0, 2.5) if (idx % 2 == 0) else 0.0,
                scale=1.32 if is_sc else 1.0,
                archetype=arch,
                seed_phase=self.rng.uniform(0.0, math.tau),
                dark_slot_angle=slot_offsets[idx % len(slot_offsets)],
                dark_stop_dist=stop_dists[idx % len(stop_dists)],
                dark_min_dist=min_dists[idx % len(min_dists)],
                dark_inch_radius=stop_dists[idx % len(stop_dists)],
                tilt_sign=-1.0 if idx % 2 else 1.0,
                broken_tilt_deg=self.rng.uniform(44.0, 58.0) if not is_sc else self.rng.uniform(38.0, 48.0),
                shake_prone=shake_prone,
                shake_cd=self.rng.uniform(1.2, 4.2),
                shear_phase=self.rng.uniform(0.0, 0.55),
                next_chatter_t=self.age + self.rng.uniform(3.0, 9.0),
            ))

    def _on_enter_dark_mode(self, player_pos: np.ndarray, player_yaw: float):
        """Assign evenly-spaced staring slots sorted by real bearing (ZERO teleporting, ZERO path crossing!)."""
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
            r.cover_trunk_xz = None
            r.dark_slot_angle = base_ang + (slot_i * math.tau / n)
            r.dark_inch_radius = r.dark_stop_dist
            r.dark_hold_t = 0.0
            r.shake_burst_t = 0.0
            r.shake_cd = self.rng.uniform(1.4, 4.8)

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
        amp_cap: float = 1.0,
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
        rad = 0.72 if r.archetype == 'scissors' else 0.54
        if scatter is not None:
            r.pos[:], _, hit_prop = scatter.canopy_and_collide(biome_id, r.pos, radius=rad)
            hit_obs = hit_prop
        if biome_id == 3:
            r.pos[:], hit_wall = resolve_outpost_collision(r.pos, 3, radius=0.92 if r.archetype == 'scissors' else 0.84)
            hit_obs = hit_obs or hit_wall
        moved = math.hypot(float(r.pos[0]) - prev_x, float(r.pos[2]) - prev_z)
        if hit_obs and moved < move_spd * dt * 0.35:
            # Tangential sidestep around tree/rock so stalkers navigate organically around trunks
            sx, sz = -uz * r.tilt_sign, ux * r.tilt_sign
            r.pos[0] += sx * move_spd * 0.72 * dt
            r.pos[2] += sz * move_spd * 0.72 * dt
            if scatter is not None:
                r.pos[:], _, _ = scatter.canopy_and_collide(biome_id, r.pos, radius=rad)
            if biome_id == 3:
                r.pos[:], _ = resolve_outpost_collision(r.pos, 3, radius=0.92 if r.archetype == 'scissors' else 0.84)
            moved = math.hypot(float(r.pos[0]) - prev_x, float(r.pos[2]) - prev_z)

        r.pos[1] = float(ground_fn(float(r.pos[0]), float(r.pos[2])))
        target_amp = min(amp_cap, moved / max(dt * 1.05, 1e-4))
        r.walk_amp += (target_amp - r.walk_amp) * min(1.0, dt * 6.5)
        stride = (0.86 * r.scale) if r.archetype == 'scissors' else 0.74
        phase_delta = (moved / stride) * math.pi
        r.walk_phase += -phase_delta if reverse_gait else phase_delta

        # Stride-synced 3D snow footsteps for nearby dwellers (audible within 36 m!)
        r.step_accum += moved
        if r.step_accum >= stride:
            r.step_accum %= stride
            if pdist < 36.0:
                self.pending_steps.append((r.pos.copy(), r.archetype))
            if r.extra_steps_left > 0:
                r.extra_steps_left -= 1
        return moved

    def _aim_head_at_player(
        self,
        r: Roamer,
        py: float,
        pdist: float,
        face_player_yaw: float,
        dt: float,
        stare_target: float,
        tilt_deg: float = 12.0,
    ):
        r.staring += (stare_target - r.staring) * min(1.0, dt * 4.2)
        head_rel_yaw = math.atan2(math.sin(face_player_yaw - r.yaw), math.cos(face_player_yaw - r.yaw))
        eye_h = (2.05 if r.archetype == 'scissors' else 1.66) * r.scale
        eye_dy = py - (float(r.pos[1]) + eye_h)
        target_pitch = -math.atan2(eye_dy, max(1.2, pdist))
        target_roll = r.tilt_sign * math.radians(tilt_deg) * max(0.25, r.staring)
        r.head_yaw += (max(-0.95, min(0.95, head_rel_yaw)) - r.head_yaw) * min(1.0, dt * 6.2)
        r.head_pitch += (max(-0.42, min(0.42, target_pitch)) - r.head_pitch) * min(1.0, dt * 5.0)
        r.head_roll += (max(-1.05, min(1.05, target_roll)) - r.head_roll) * min(1.0, dt * 3.8)

    def _advance_scissor_audio(self, r: Roamer, dt: float, pdist: float, dark_mode: bool):
        """Continuously advance Scissor creature blade cycle and queue exact frame-synced shear snap events.
        (Teeth chattering now runs continuously 100% of the time via `soundscape.al_scissor_chatter_loop`!)"""
        snap_freq = 0.58 + 0.52 * r.walk_amp + 0.30 * r.staring + (0.14 if dark_mode else 0.0)
        old_u = r.shear_phase % 1.0
        r.shear_phase += dt * snap_freq
        new_u = r.shear_phase % 1.0
        # Blades snap shut across u ~ 0.62 -> 0.78; fire audio right at the metallic close impact (0.70)!
        crossed = (old_u < 0.70 <= new_u) or (new_u < old_u and (old_u < 0.70 or new_u >= 0.70))
        if crossed and pdist < (72.0 if dark_mode else 64.0):
            dramatic = (dark_mode or r.staring > 0.75) and (self.rng.random() < 0.35)
            self.pending_shears.append((r.pos.copy(), dramatic))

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
        self.age += dt
        px, py, pz = float(player_pos[0]), float(player_pos[1]), float(player_pos[2])

        # Smooth player XZ velocity estimate for predictive intercept stalking!
        cur_xz = np.array([px, pz], dtype=float)
        if self._prev_player_xz is not None:
            inst_v = (cur_xz - self._prev_player_xz) / max(dt, 1e-4)
            inst_mag = float(np.linalg.norm(inst_v))
            if inst_mag < 25.0:  # Ignore teleport/reset jumps
                self._player_vel_xz += (inst_v - self._player_vel_xz) * min(1.0, dt * 3.5)
        self._prev_player_xz = cur_xz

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
            # Leaving Dark Mode (only after sprinting >180m from Red Tree or switching biome)
            for r in self.roamers:
                away = math.atan2(float(r.pos[0]) - px, float(r.pos[2]) - pz)
                r.target_xz = self._pick_waypoint(px + math.sin(away) * 26.0, pz + math.cos(away) * 26.0, biome_id, 14.0, 40.0)
                r.pause_left = self.rng.uniform(0.4, 1.5)
                r.stalk_state = 'wander'
                r.reverse_walk = False
                r.head_shake = 0.0
                r.peek_lean = 0.0
        self._was_dark = bool(dark_mode)

        # Rain/Whiteout boldness: poor visibility tightens stalker comfort band slightly (still slow-burn!)
        cov = max(0.0, min(1.0, float(weather_cover)))
        stalk_min_d = 14.0 - cov * 3.2   # 14.0m clear -> 10.8m heavy rain/whiteout
        stalk_max_d = 29.0 - cov * 5.8   # 29.0m clear -> 23.2m heavy rain/whiteout

        # Dynamic pre-Red-Tree stalker assignment: keep at most 1-2 active stalkers (always favoring fast Apex Scissor!)
        if not dark_mode:
            self._assign_timer -= dt
            active_stalkers = [r for r in self.roamers if r.stalk_state != 'wander']
            if self._assign_timer <= 0.0 and len(active_stalkers) < 2:
                self._assign_timer = self.rng.uniform(5.0, 10.0)
                cands = []
                for idx, r in enumerate(self.roamers):
                    if r.stalk_state != 'wander' or r.stalk_cooldown > 0.0:
                        continue
                    dx_p = float(r.pos[0]) - px
                    dz_p = float(r.pos[2]) - pz
                    d_p = math.hypot(dx_p, dz_p)
                    v_dot = (dx_p * fx + dz_p * fz) / max(d_p, 1e-4)
                    # Apex Scissor hunts across much wider range (up to 145 m); others only stalk when you enter their zone!
                    max_recruit = 145.0 if r.archetype == 'scissors' else 72.0
                    max_dot = 0.90 if (r.archetype == 'scissors' and d_p > 24.0) else 0.74
                    if 14.0 <= d_p <= max_recruit and v_dot < max_dot:
                        score = d_p - (48.0 if r.archetype == 'scissors' else 0.0)
                        cands.append((score, idx, r))
                cands.sort(key=lambda it: it[0])
                for slot_k, (_, _, chosen) in enumerate(cands[: max(0, 2 - len(active_stalkers))]):
                    chosen.stalk_state = 'trail'
                    chosen.stalk_timer = self.rng.uniform(18.0, 32.0)
                    chosen.pause_left = 0.0
                    chosen.caught_timer = 0.0
                    chosen.eye_lock_notified = False
                    # First recruited stalker / Apex Scissor intercepts AHEAD behind cover; others flank/trail behind!
                    ahead_bias = (chosen.archetype == 'scissors') or (slot_k == 0)
                    chosen.reverse_walk = (not ahead_bias) and (self.rng.random() < 0.20)
                    if chosen.reverse_walk:
                        self.reverse_walks_started += 1
                    tgt, trunk_xz, trunk_r = self._pick_intercept_cover_spot(
                        px, pz, fx, fz, biome_id, scatter, stalk_min_d, stalk_max_d,
                        preferred_side=chosen.tilt_sign, ahead_bias=ahead_bias, archetype=chosen.archetype,
                    )
                    chosen.target_xz = tgt
                    chosen.cover_trunk_xz = trunk_xz
                    chosen.cover_trunk_r = trunk_r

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

            if r.archetype == 'scissors':
                self._advance_scissor_audio(r, dt, pdist, dark_mode=dark_mode)

            if dark_mode:
                # ---- RED TREE DARK MODE: converge to ring -> tense stare -> agonizing slow inching + Silent Hill head-shaking! ----
                r.peek_lean += (0.0 - r.peek_lean) * min(1.0, dt * 5.0)
                slot_x = px + math.sin(r.dark_slot_angle) * r.dark_inch_radius
                slot_z = pz + math.cos(r.dark_slot_angle) * r.dark_inch_radius
                sdx = slot_x - float(r.pos[0])
                sdz = slot_z - float(r.pos[2])
                sdist = math.hypot(sdx, sdz)

                at_ring = (pdist <= r.dark_inch_radius + 0.65) or (sdist <= 0.85)
                if at_ring:
                    r.dark_hold_t += dt
                    diff = math.atan2(math.sin(face_player_yaw - r.yaw), math.cos(face_player_yaw - r.yaw))
                    r.yaw += diff * min(1.0, dt * 4.5)
                    r.staring += (1.0 - r.staring) * min(1.0, dt * 3.8)

                    # After holding an unsettling 3.6s stare at the fixed ring, agonizingly INCH INWARD even slower!
                    if r.dark_hold_t >= 3.6 and r.dark_inch_radius > r.dark_min_dist:
                        # Creep noticeably slower when you stare dead-on at them, faster behind your back!
                        inch_rate = 0.028 if view_dot > 0.78 else 0.068
                        r.dark_inch_radius = max(r.dark_min_dist, r.dark_inch_radius - inch_rate * dt)

                    # Gently shuffle inward as dark_inch_radius tightens (never crossing dark_min_dist!)
                    radial_excess = pdist - r.dark_inch_radius
                    if radial_excess > 0.06 and pdist > r.dark_min_dist + 0.04:
                        creep_spd = min(0.16, max(0.045, radial_excess * 0.45))
                        self._move_roamer_step(
                            r, to_px, to_pz, creep_spd, dt, biome_id, ground_fn, scatter, pdist,
                            reverse_gait=False, allow_close_outpost=True, amp_cap=0.22,
                        )
                    else:
                        r.walk_amp += (0.0 - r.walk_amp) * min(1.0, dt * 6.5)
                else:
                    desired_yaw = math.atan2(sdx, sdz) if pdist < 9.5 else face_player_yaw
                    diff = math.atan2(math.sin(desired_yaw - r.yaw), math.cos(desired_yaw - r.yaw))
                    r.yaw += diff * min(1.0, dt * 4.8)
                    # Smooth distant map-wide convergence speed (faster for Apex Scissor, braking cleanly as they enter view!)
                    far_boost = 3.25 * min(1.0, max(0.0, (pdist - 14.0) / 55.0))
                    base_spd = (2.15 + 0.25 * (idx % 3) + far_boost) * (1.22 if r.archetype == 'scissors' else 1.0)
                    approach_spd = base_spd * min(1.0, max(0.35, (pdist - r.dark_inch_radius) / 4.2))
                    nx = float(r.pos[0]) + math.sin(r.yaw) * approach_spd * dt
                    nz = float(r.pos[2]) + math.cos(r.yaw) * approach_spd * dt
                    if math.hypot(nx - px, nz - pz) >= r.dark_min_dist:
                        prev_x, prev_z = float(r.pos[0]), float(r.pos[2])
                        r.pos[0] = nx
                        r.pos[2] = nz
                        hit_dark_obs = False
                        rad = 0.72 if r.archetype == 'scissors' else 0.52
                        if scatter is not None:
                            r.pos[:], _, hit_dark_obs = scatter.canopy_and_collide(biome_id, r.pos, radius=rad)
                        if biome_id == 3:
                            r.pos[:], hit_w = resolve_outpost_collision(r.pos, 3, radius=0.92 if r.archetype == 'scissors' else 0.88)
                            hit_dark_obs = hit_dark_obs or hit_w
                        for other in self.roamers:
                            if other is r:
                                continue
                            ox = float(r.pos[0] - other.pos[0])
                            oz = float(r.pos[2] - other.pos[2])
                            od = math.hypot(ox, oz)
                            sep = 2.05 if (r.archetype == 'scissors' or other.archetype == 'scissors') else 1.44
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
                                r.pos[:], _, _ = scatter.canopy_and_collide(biome_id, r.pos, radius=rad)
                            if biome_id == 3:
                                r.pos[:], _ = resolve_outpost_collision(r.pos, 3, radius=0.92 if r.archetype == 'scissors' else 0.88)
                            moved = math.hypot(float(r.pos[0]) - prev_x, float(r.pos[2]) - prev_z)
                        r.pos[1] = float(ground_fn(float(r.pos[0]), float(r.pos[2])))
                        target_amp = min(1.0, moved / max(dt * 1.15, 1e-4))
                        r.walk_amp += (target_amp - r.walk_amp) * min(1.0, dt * 6.5)
                        stride = (0.86 * r.scale) if r.archetype == 'scissors' else 0.74
                        r.walk_phase += (moved / stride) * math.pi
                        r.step_accum += moved
                        if r.step_accum >= stride:
                            r.step_accum %= stride
                            if pdist < 30.0:
                                self.pending_steps.append((r.pos.copy(), r.archetype))
                        settled_behind = (pdist <= r.dark_inch_radius + 1.35) and (moved < approach_spd * dt * 0.25)
                        if settled_behind:
                            diff_f = math.atan2(math.sin(face_player_yaw - r.yaw), math.cos(face_player_yaw - r.yaw))
                            r.yaw += diff_f * min(1.0, dt * 4.5)
                            r.staring += (1.0 - r.staring) * min(1.0, dt * 3.5)
                        else:
                            r.staring += (0.52 - r.staring) * min(1.0, dt * 2.5)
                    else:
                        r.walk_amp += (0.0 - r.walk_amp) * min(1.0, dt * 6.5)
                        r.staring += (1.0 - r.staring) * min(1.0, dt * 3.5)

                # Dark Mode ONLY: Violent intermittent Silent Hill / Jacob's Ladder head-shaking + grotesque broken-neck tilts!
                if r.shake_prone and pdist < 14.0:
                    if r.shake_burst_t > 0.0:
                        r.shake_burst_t = max(0.0, r.shake_burst_t - dt)
                        target_shk = 0.75 if r.archetype == 'scissors' else 1.0
                    else:
                        target_shk = 0.0
                        r.shake_cd -= dt * (1.45 if pdist < 5.5 else 0.85)
                        if r.shake_cd <= 0.0:
                            r.shake_burst_t = self.rng.uniform(0.85, 2.15)
                            r.shake_cd = self.rng.uniform(2.2, 5.4)
                            if r.archetype != 'scissors' and pdist < 7.5 and self.rng.random() < 0.35:
                                self.pending_chatter.append((r.pos.copy(), r.archetype))
                else:
                    target_shk = 0.0
                r.head_shake += (target_shk - r.head_shake) * min(1.0, dt * (18.0 if target_shk > 0.1 else 10.0))

                # Grotesque broken-neck tilts (36..58 deg) on close staring creatures!
                dark_tilt = r.broken_tilt_deg if (r.shake_prone or (idx % 2 == 0)) else 18.0
                self._aim_head_at_player(r, py, pdist, face_player_yaw, dt, stare_target=r.staring, tilt_deg=dark_tilt)
                continue

            # ---- PRE-RED-TREE INTELLIGENT STALKER & SLOW-BURN PARANOIA ----
            # Head-shaking is STRICTLY reserved for Dark Mode!
            r.head_shake += (0.0 - r.head_shake) * min(1.0, dt * 10.0)
            if r.stalk_cooldown > 0.0:
                r.stalk_cooldown = max(0.0, r.stalk_cooldown - dt)

            # Track direct CLOSE player eye-contact onto this creature (no 35m distant pixel triggers!)
            player_looking = (view_dot > 0.90) and (pdist <= 18.0)
            in_player_fov = (view_dot > 0.24) and (pdist <= 64.0)
            if player_looking:
                r.caught_timer += dt
            else:
                r.caught_timer = max(0.0, r.caught_timer - dt * 1.6)

            if r.stalk_state != 'wander':
                if pdist < 28.0:
                    stalker_near = True
                r.stalk_timer -= dt

                # Caught directly in player's gaze during trail or peek_cover!
                if r.stalk_state in ('trail', 'peek_cover') and r.caught_timer >= 0.18:
                    was_peeking = (r.stalk_state == 'peek_cover') and (r.cover_trunk_xz is not None)
                    r.reverse_walk = False
                    if not r.eye_lock_notified and pdist <= 18.0:
                        r.eye_lock_notified = True
                        self.eye_contact_event = (idx, r.archetype, pdist)
                    if was_peeking and self.rng.random() < 0.48:
                        # Eerie slow retraction straight back behind the tree trunk when you look right at it!
                        r.stalk_state = 'retract_cover'
                        r.stalk_timer = self.rng.uniform(1.6, 2.8)
                    else:
                        r.stalk_state = 'gaze_freeze'
                        if r.archetype == 'scissors':
                            r.stalk_timer = self.rng.uniform(2.8, 4.4)
                        elif r.archetype == 'monster':
                            r.stalk_timer = self.rng.uniform(1.5, 2.5)
                        else:
                            r.stalk_timer = self.rng.uniform(2.0, 3.2)
                        self.gaze_freezes_triggered += 1

                # Safety personal boundary (pure slow-burn paranoia — NEVER rushes into melee!)
                if pdist < max(9.0, stalk_min_d - 2.2) and r.stalk_state in ('trail', 'peek_cover'):
                    r.stalk_state = 'backwalk' if self.rng.random() < 0.65 else 'slip_away'
                    r.reverse_walk = (r.stalk_state == 'backwalk')
                    if r.reverse_walk:
                        self.reverse_walks_started += 1
                    r.stalk_timer = self.rng.uniform(4.2, 7.0)

                if r.stalk_state == 'trail':
                    r.peek_lean += (0.0 - r.peek_lean) * min(1.0, dt * 5.0)
                    # If the player suddenly stops while we're trailing behind them, take 1-2 eerie extra crunching steps then freeze!
                    if just_stopped and view_dot < 0.20 and pdist < 28.0 and r.extra_steps_left == 0:
                        r.extra_steps_left = self.rng.randint(1, 2)
                        r.pause_left = 0.0

                    dx = float(r.target_xz[0] - r.pos[0])
                    dz = float(r.target_xz[1] - r.pos[2])
                    tdist = math.hypot(dx, dz)

                    if pdist > (155.0 if r.archetype == 'scissors' else 92.0) or r.stalk_timer <= 0.0:
                        r.stalk_state = 'wander'
                        r.reverse_walk = False
                        r.cover_trunk_xz = None
                        r.stalk_cooldown = self.rng.uniform(8.0, 16.0) if r.archetype == 'scissors' else self.rng.uniform(14.0, 26.0)
                    elif tdist < 1.35 or (not self._player_was_moving and r.extra_steps_left == 0 and pdist <= stalk_max_d and view_dot < 0.30):
                        # Arrived behind tree cover — transition to quiet lateral tree-peeking!
                        r.stalk_state = 'peek_cover'
                        r.reverse_walk = False
                        r.stalk_timer = self.rng.uniform(6.5, 13.5)
                        r.walk_amp += (0.0 - r.walk_amp) * min(1.0, dt * 6.0)
                        self.peeks_started += 1
                    else:
                        # Refresh intercept ambush if player moved far past the target tree (only while unseen!)
                        tgt_to_p = math.hypot(float(r.target_xz[0]) - px, float(r.target_xz[1]) - pz)
                        if (tgt_to_p > stalk_max_d + 12.0 or tgt_to_p < stalk_min_d - 2.5) and not in_player_fov:
                            tgt, trunk_xz, trunk_r = self._pick_intercept_cover_spot(
                                px, pz, fx, fz, biome_id, scatter, stalk_min_d, stalk_max_d,
                                preferred_side=r.tilt_sign, ahead_bias=True, archetype=r.archetype,
                            )
                            r.target_xz = tgt
                            r.cover_trunk_xz = trunk_xz
                            r.cover_trunk_r = trunk_r
                            dx = float(r.target_xz[0] - r.pos[0])
                            dz = float(r.target_xz[1] - r.pos[2])
                        desired_yaw = math.atan2(dx, dz)
                        diff = math.atan2(math.sin(desired_yaw - r.yaw), math.cos(desired_yaw - r.yaw))
                        r.yaw += diff * min(1.0, dt * 4.5)
                        # INTELLIGENT UNSEEN RELOCATION: Apex Scissor glides swiftly (up to 5.4 m/s) ONLY when strictly
                        # outside player's FOV, dropping to controlled predatory stalking the instant it enters view!
                        if not in_player_fov and pdist > 14.0:
                            unseen_cap = 5.40 if r.archetype == 'scissors' else 3.20
                            trail_spd = max(r.speed * 2.1, min(unseen_cap, max(2.4, player_speed * 1.55)))
                        else:
                            vis_cap = 2.05 if r.archetype == 'scissors' else 1.45
                            trail_spd = max(0.85, min(vis_cap, max(r.speed, player_speed * 0.85)))
                        self._move_roamer_step(
                            r, dx, dz, trail_spd, dt, biome_id, ground_fn, scatter, pdist, reverse_gait=r.reverse_walk,
                        )
                        self._aim_head_at_player(r, py, pdist, face_player_yaw, dt, stare_target=0.58, tilt_deg=12.0)
                    continue

                elif r.stalk_state == 'peek_cover':
                    # Hide behind real tree trunk, smoothly extend lateral `peek_lean` out around bark edge,
                    # AND orbit the opposite side of the trunk if the player strafes sideways!
                    if r.cover_trunk_xz is not None:
                        tx, tz = float(r.cover_trunk_xz[0]), float(r.cover_trunk_xz[1])
                        vx_t, vz_t = tx - px, tz - pz
                        vd = max(1e-4, math.hypot(vx_t, vz_t))
                        ux, uz = vx_t / vd, vz_t / vd
                        back_d = r.cover_trunk_r + (0.72 if r.archetype == 'scissors' else 0.58)
                        orbit_x = tx + ux * back_d
                        orbit_z = tz + uz * back_d
                        odx = orbit_x - float(r.pos[0])
                        odz = orbit_z - float(r.pos[2])
                        od = math.hypot(odx, odz)
                        if od > 0.14 and od < 3.5:
                            # Smoothly mirror-orbit behind trunk as player strafes!
                            self._move_roamer_step(
                                r, odx, odz, min(1.35, od * 2.4), dt, biome_id, ground_fn, scatter, pdist,
                                reverse_gait=False, amp_cap=0.35,
                            )
                        else:
                            r.walk_amp += (0.0 - r.walk_amp) * min(1.0, dt * 6.5)
                        # Face toward the player behind the trunk and lean upper body out around the edge!
                        diff = math.atan2(math.sin(face_player_yaw - r.yaw), math.cos(face_player_yaw - r.yaw))
                        r.yaw += diff * min(1.0, dt * 3.8)
                        target_lean = r.tilt_sign * (0.88 if r.archetype != 'scissors' else 0.78)
                        r.peek_lean += (target_lean - r.peek_lean) * min(1.0, dt * 2.6)
                    else:
                        peek_body_yaw = face_player_yaw + r.tilt_sign * 0.42
                        diff = math.atan2(math.sin(peek_body_yaw - r.yaw), math.cos(peek_body_yaw - r.yaw))
                        r.yaw += diff * min(1.0, dt * 2.8)
                        r.walk_amp += (0.0 - r.walk_amp) * min(1.0, dt * 6.5)
                        r.peek_lean += (r.tilt_sign * 0.55 - r.peek_lean) * min(1.0, dt * 2.2)

                    # Grotesque broken-neck head tilt (40..54 deg) peeking around the pine!
                    self._aim_head_at_player(r, py, pdist, face_player_yaw, dt, stare_target=0.88, tilt_deg=r.broken_tilt_deg)
                    if r.stalk_timer <= 0.0 or pdist > stalk_max_d + 10.0:
                        if pdist < 62.0 and self.rng.random() < 0.72:
                            r.stalk_state = 'trail'
                            r.stalk_timer = self.rng.uniform(15.0, 26.0)
                            r.tilt_sign = -r.tilt_sign if self.rng.random() < 0.50 else r.tilt_sign
                            tgt, trunk_xz, trunk_r = self._pick_intercept_cover_spot(
                                px, pz, fx, fz, biome_id, scatter, stalk_min_d, stalk_max_d,
                                preferred_side=r.tilt_sign, ahead_bias=True, archetype=r.archetype,
                            )
                            r.target_xz = tgt
                            r.cover_trunk_xz = trunk_xz
                            r.cover_trunk_r = trunk_r
                        else:
                            r.stalk_state = 'slip_away'
                            r.stalk_timer = self.rng.uniform(4.5, 7.5)
                    continue

                elif r.stalk_state == 'retract_cover':
                    # Caught peeking: slowly pull torso & tilted head STRAIGHT BACK behind the bark, then vanish!
                    r.walk_amp += (0.0 - r.walk_amp) * min(1.0, dt * 8.0)
                    r.peek_lean += (0.0 - r.peek_lean) * min(1.0, dt * 2.8)
                    self._aim_head_at_player(r, py, pdist, face_player_yaw, dt, stare_target=0.85, tilt_deg=r.broken_tilt_deg * 0.75)
                    if r.stalk_timer <= 0.0:
                        if self.rng.random() < 0.55:
                            r.stalk_state = 'backwalk'
                            r.reverse_walk = True
                            self.reverse_walks_started += 1
                            r.stalk_timer = self.rng.uniform(4.2, 6.8)
                        else:
                            r.stalk_state = 'slip_away'
                            r.stalk_timer = self.rng.uniform(4.5, 7.5)
                    continue

                elif r.stalk_state == 'gaze_freeze':
                    # Dead-still frozen stare when caught looking, holding grotesque broken-neck tilt!
                    r.walk_amp += (0.0 - r.walk_amp) * min(1.0, dt * 10.0)
                    r.peek_lean += (0.0 - r.peek_lean) * min(1.0, dt * 2.0)
                    self._aim_head_at_player(r, py, pdist, face_player_yaw, dt, stare_target=0.96, tilt_deg=r.broken_tilt_deg)
                    # If the player looks away while frozen, seize the moment to reposition to a new intercept tree!
                    if not player_looking and r.caught_timer <= 0.02 and r.stalk_timer < 1.8:
                        r.stalk_state = 'trail'
                        r.stalk_timer = self.rng.uniform(14.0, 24.0)
                        r.eye_lock_notified = False
                        tgt, trunk_xz, trunk_r = self._pick_intercept_cover_spot(
                            px, pz, fx, fz, biome_id, scatter, stalk_min_d, stalk_max_d,
                            preferred_side=-r.tilt_sign, ahead_bias=True, archetype=r.archetype,
                        )
                        r.target_xz = tgt
                        r.cover_trunk_xz = trunk_xz
                        r.cover_trunk_r = trunk_r
                    elif r.stalk_timer <= 0.0:
                        # 62% chance: uncanny BACKWALK retreat (eyes locked dead-on while walking backwards into trees!)
                        if self.rng.random() < 0.62:
                            r.stalk_state = 'backwalk'
                            r.reverse_walk = True
                            self.reverse_walks_started += 1
                            r.stalk_timer = self.rng.uniform(4.5, 7.8)
                        else:
                            r.stalk_state = 'slip_away'
                            r.reverse_walk = False
                            r.stalk_timer = self.rng.uniform(5.0, 8.5)
                    continue

                elif r.stalk_state == 'backwalk':
                    # Uncanny mind-game: body & broken-neck eyes stay LOCKED dead-on while stepping BACKWARDS into trees!
                    r.peek_lean += (0.0 - r.peek_lean) * min(1.0, dt * 4.0)
                    diff = math.atan2(math.sin(face_player_yaw - r.yaw), math.cos(face_player_yaw - r.yaw))
                    r.yaw += diff * min(1.0, dt * 5.2)
                    away_yaw = face_player_yaw + math.pi + r.tilt_sign * 0.44
                    bx = math.sin(away_yaw)
                    bz = math.cos(away_yaw)
                    bw_spd = r.speed * (0.76 if r.archetype == 'scissors' else 0.84)
                    self._move_roamer_step(
                        r, bx, bz, bw_spd, dt, biome_id, ground_fn, scatter, pdist, reverse_gait=True,
                    )
                    self._aim_head_at_player(r, py, pdist, face_player_yaw, dt, stare_target=0.94, tilt_deg=r.broken_tilt_deg * 0.85)
                    if r.stalk_timer <= 0.0 or pdist > 44.0:
                        r.stalk_state = 'wander'
                        r.reverse_walk = False
                        r.cover_trunk_xz = None
                        r.stalk_cooldown = self.rng.uniform(10.0, 20.0)
                        r.target_xz = self._pick_waypoint(float(r.pos[0]) + bx * 18.0, float(r.pos[2]) + bz * 18.0, biome_id, 14.0, 38.0)
                    continue

                elif r.stalk_state == 'slip_away':
                    # Smooth lateral fade behind nearby trees/fog back into wandering
                    r.peek_lean += (0.0 - r.peek_lean) * min(1.0, dt * 4.5)
                    slip_yaw = face_player_yaw + math.pi + r.tilt_sign * 0.92
                    sx, sz = math.sin(slip_yaw), math.cos(slip_yaw)
                    diff = math.atan2(math.sin(slip_yaw - r.yaw), math.cos(slip_yaw - r.yaw))
                    r.yaw += diff * min(1.0, dt * 3.8)
                    slip_spd = r.speed * (1.85 if not in_player_fov else 1.08)
                    self._move_roamer_step(
                        r, sx, sz, slip_spd, dt, biome_id, ground_fn, scatter, pdist, reverse_gait=False,
                    )
                    self._aim_head_at_player(r, py, pdist, face_player_yaw, dt, stare_target=0.48, tilt_deg=14.0)
                    if r.stalk_timer <= 0.0 or pdist > 46.0:
                        r.stalk_state = 'wander'
                        r.reverse_walk = False
                        r.cover_trunk_xz = None
                        r.stalk_cooldown = self.rng.uniform(10.0, 20.0)
                        r.target_xz = self._pick_waypoint(float(r.pos[0]) + sx * 18.0, float(r.pos[2]) + sz * 18.0, biome_id, 16.0, 42.0)
                    continue

            # ---- NORMAL NEUTRAL WANDERING (with subtle occasional uncanny head glance or brief reverse-gait!) ----
            r.staring += (0.0 - r.staring) * min(1.0, dt * 3.0)
            r.peek_lean += (0.0 - r.peek_lean) * min(1.0, dt * 4.0)
            if pdist < 30.0 and view_dot > 0.55:
                head_rel = math.atan2(math.sin(face_player_yaw - r.yaw), math.cos(face_player_yaw - r.yaw))
                r.head_yaw += (max(-0.62, min(0.62, head_rel * 0.72)) - r.head_yaw) * min(1.0, dt * 3.2)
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
                r.pause_left = self.rng.uniform(2.5, 6.5)
                # Patrol across the whole map instead of clustering around the player!
                r.target_xz = self._pick_waypoint(float(r.pos[0]), float(r.pos[2]), biome_id, 28.0, 95.0)
                r.reverse_walk = self.rng.random() < 0.16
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
