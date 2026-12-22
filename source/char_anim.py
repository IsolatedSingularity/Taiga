"""Biomechanical 15-bone hierarchical skeletal pose solver + baked Meshy/Mixamo clip playback for Taiga.

Drives both the first-person Goth Girl player body and the roaming horror figures:
  - `player`: natural human gait with double-peak knee flexion & contralateral arm swing
  - `monster`: grotesque hunched twisted torso, asymmetric dragging limp with erratic lurch
    timing, and dead-weight forward-hanging clawing arms (ZERO polite pedestrian arm swing!)
  - `killer`: cold rigid motionless upper body with heavy dead-still arms hanging straight at
    sides (uncanny Michael Myers / The Strangers stalk)
  - `scissors`: heavy predatory hunched lunge with aggressive asymmetric scissor-jaw slams
  - Optional baked Meshy.ai Animate / Mixamo `.npz` keyframe animation clips (`assets/chars/anims/`),
    automatically layered beneath live eye-tracking, `peek_lean`, broken-neck tilts, and Dark Mode
    Silent Hill violent head-shaking!
"""
from __future__ import annotations
import math
from pathlib import Path
import numpy as np

NUM_BONES = 15

# Canonical bone indices matching source/tools/import_psx_chars.py
B_HIPS = 0
B_SPINE = 1
B_CHEST = 2
B_NECK = 3
B_HEAD = 4
B_L_UARM = 5
B_L_FARM = 6
B_R_UARM = 7
B_R_FARM = 8
B_L_THIGH = 9
B_L_SHIN = 10
B_L_FOOT = 11
B_R_THIGH = 12
B_R_SHIN = 13
B_R_FOOT = 14


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float32)


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def _euler_yxz(rx: float = 0.0, ry: float = 0.0, rz: float = 0.0) -> np.ndarray:
    """Closed-form analytical composition R = Ry * Rx * Rz (zero intermediate matmuls)."""
    cx, sx = (1.0, 0.0) if rx == 0.0 else (math.cos(rx), math.sin(rx))
    cy, sy = (1.0, 0.0) if ry == 0.0 else (math.cos(ry), math.sin(ry))
    cz, sz = (1.0, 0.0) if rz == 0.0 else (math.cos(rz), math.sin(rz))
    return np.array((
        (cy * cz + sy * sx * sz, -cy * sz + sy * sx * cz, sy * cx),
        (cx * sz,                 cx * cz,                -sx),
        (-sy * cz + cy * sx * sz, sy * sz + cy * sx * cz,  cy * cx),
    ), dtype=np.float32)


def _rot_axis(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation matrix around arbitrary unit axis."""
    if abs(angle) < 1e-7:
        return np.eye(3, dtype=np.float32)
    ax = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(ax))
    if n < 1e-7:
        return np.eye(3, dtype=np.float32)
    ux, uy, uz = ax / n
    c, s = math.cos(angle), math.sin(angle)
    omc = 1.0 - c
    return np.array([
        [c + ux * ux * omc,      ux * uy * omc - uz * s, ux * uz * omc + uy * s],
        [uy * ux * omc + uz * s, c + uy * uy * omc,      uy * uz * omc - ux * s],
        [uz * ux * omc - uy * s, uz * uy * omc + ux * s, c + uz * uz * omc],
    ], dtype=np.float32)


def _orthonormalize_rot(M: np.ndarray) -> np.ndarray:
    """Fast Gram-Schmidt re-orthonormalization of a blended 3x3 rotation matrix (SVD fallback if degenerate)."""
    c0 = M[:, 0].astype(np.float64)
    n0 = math.sqrt(float(c0[0] * c0[0] + c0[1] * c0[1] + c0[2] * c0[2]))
    if n0 > 1e-6:
        c0 /= n0
        c1 = M[:, 1].astype(np.float64)
        c1 = c1 - float(c0[0] * c1[0] + c0[1] * c1[1] + c0[2] * c1[2]) * c0
        n1 = math.sqrt(float(c1[0] * c1[0] + c1[1] * c1[1] + c1[2] * c1[2]))
        if n1 > 1e-6:
            c1 /= n1
            c2 = np.array((
                c0[1] * c1[2] - c0[2] * c1[1],
                c0[2] * c1[0] - c0[0] * c1[2],
                c0[0] * c1[1] - c0[1] * c1[0],
            ), dtype=np.float64)
            return np.column_stack((c0, c1, c2)).astype(np.float32)
    u, _, vt = np.linalg.svd(M.astype(np.float64))
    R = u @ vt
    if np.linalg.det(R) < 0.0:
        u[:, -1] *= -1.0
        R = u @ vt
    return R.astype(np.float32)


def _knee_curve(phase: float) -> float:
    """Biomechanical human knee flexion angle in radians (always >= 0, bends backward!)."""
    u = (phase % math.tau) / math.tau
    load = math.exp(-((u - 0.12) / 0.095) ** 2) * 0.18
    swing = math.exp(-((u - 0.68) / 0.165) ** 2) * 0.94
    return 0.04 + load + swing


def _ankle_curve(phase: float) -> float:
    """Ankle pitch angle in radians (negative = dorsiflexion toe-up, positive = toe-off push)."""
    u = (phase % math.tau) / math.tau
    heel_up = -0.14 * math.exp(-((u - 0.02) / 0.08) ** 2)
    toe_push = +0.26 * math.exp(-((u - 0.52) / 0.11) ** 2)
    swing_clear = -0.12 * math.exp(-((u - 0.72) / 0.14) ** 2)
    return heel_up + toe_push + swing_clear


class BakedAnimClip:
    """Sampled 15-bone local-rotation keyframe animation (exported from Meshy.ai Animate or Mixamo)."""

    def __init__(self, local_rots: np.ndarray, root_y: np.ndarray, duration: float):
        self.local_rots = np.asarray(local_rots, dtype=np.float32)  # (T, 15, 3, 3)
        self.root_y = np.asarray(root_y, dtype=np.float32)          # (T,)
        self.duration = max(0.05, float(duration))
        self.num_frames = int(self.local_rots.shape[0])

    @classmethod
    def load(cls, path: Path) -> 'BakedAnimClip':
        z = np.load(str(path))
        return cls(z['local_rots'], z['root_y'], float(z['duration']))

    def sample(self, norm_phase: float) -> tuple[list[np.ndarray], float]:
        """Sample looping clip at normalized phase u in [0, 1)."""
        u = float(norm_phase) % 1.0
        f = u * self.num_frames
        i0 = int(f) % self.num_frames
        i1 = (i0 + 1) % self.num_frames
        a = f - math.floor(f)
        rots = []
        for b in range(NUM_BONES):
            M = self.local_rots[i0, b] * (1.0 - a) + self.local_rots[i1, b] * a
            rots.append(_orthonormalize_rot(M))
        ry = float(self.root_y[i0] * (1.0 - a) + self.root_y[i1] * a)
        return rots, ry


def load_baked_clips(anims_dir: Path) -> dict[str, BakedAnimClip]:
    """Load any Meshy.ai / Mixamo baked `.npz` clips found in `source/assets/chars/anims/`."""
    clips: dict[str, BakedAnimClip] = {}
    if not anims_dir.exists():
        return clips
    for p in sorted(anims_dir.glob('*.npz')):
        try:
            clips[p.stem.lower()] = BakedAnimClip.load(p)
        except Exception:
            continue
    return clips


class CharacterRig:
    """Holds bind-pose skeleton metadata for a character and computes 16 GPU skinning mat4s."""

    def __init__(
        self,
        joints: np.ndarray,
        parents: np.ndarray,
        rest_arm_rad: float,
        torso_half_w: float,
        height: float,
        rig_kind: str = 'humanoid',
        shear_axis: np.ndarray | None = None,
        clips: dict[str, BakedAnimClip] | None = None,
    ):
        self.joints = np.asarray(joints, dtype=np.float32).reshape(NUM_BONES, 3)
        self.parents = np.asarray(parents, dtype=np.int32).reshape(NUM_BONES)
        self.rest_arm_rad = float(rest_arm_rad)
        self.torso_half_w = float(torso_half_w)
        self.height = float(height)
        self.rig_kind = str(rig_kind or 'humanoid')
        self.clips: dict[str, BakedAnimClip] = dict(clips) if clips else {}
        if shear_axis is not None:
            sa = np.asarray(shear_axis, dtype=np.float32).reshape(3)
            sn = float(np.linalg.norm(sa))
            self.shear_axis = (sa / sn) if sn > 1e-5 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        else:
            self.shear_axis = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        # Precompute parent-relative bind offsets & fast FK caches
        self.local_off = np.zeros((NUM_BONES, 3), dtype=np.float32)
        for i in range(NUM_BONES):
            p = int(self.parents[i])
            self.local_off[i] = self.joints[i] if p < 0 else (self.joints[i] - self.joints[p])
        self._parents_list = [int(p) for p in self.parents]
        self._off_list = [self.local_off[i].copy() for i in range(NUM_BONES)]
        self._joints_list = [self.joints[i].copy() for i in range(NUM_BONES)]
        self._skin_tmpl = np.broadcast_to(np.eye(4, dtype=np.float32), (16, 4, 4)).copy()

    def _compute_scissors_skin_matrices(
        self,
        walk_phase: float,
        walk_amp: float,
        time: float,
        seed_phase: float,
        head_yaw: float,
        head_pitch: float,
        head_roll: float,
        staring: float,
        peek_lean: float = 0.0,
        head_shake: float = 0.0,
        shear_phase: float | None = None,
    ) -> np.ndarray:
        """Dedicated 15-bone animation solver for the towering 1.32x Apex Scissor predator."""
        amp = max(0.0, min(1.0, float(walk_amp)))
        stare = max(0.0, min(1.0, float(staring)))
        lean = max(-1.0, min(1.0, float(peek_lean)))
        shk = max(0.0, min(1.0, float(head_shake)))

        # Predatory asymmetric stalking stride: surging forward lurch instead of smooth metronome walking
        p_raw = float(walk_phase)
        pR = p_raw + 0.22 * math.sin(2.0 * p_raw)
        pL = pR + math.pi
        hip_swing = 0.42 * amp
        r_thigh_rx = -(math.sin(pR) * hip_swing + 0.07 * amp)
        l_thigh_rx = -(math.sin(pL) * hip_swing * 0.88 + 0.05 * amp)
        r_knee_rx = _knee_curve(pR) * 0.92 * amp
        l_knee_rx = _knee_curve(pL) * 0.72 * amp

        # Aggressive hunched predator silhouette + heavy uneven shoulder roll & lateral tree-peek lean
        breath_wave = math.sin(time * (1.65 + 0.65 * stare) + seed_phase)
        pelvis_bob = (-math.cos(2.0 * pR) * 0.042 - 0.018) * amp
        pelvis_yaw = math.sin(pR) * 0.115 * amp
        pelvis_roll = math.cos(pR) * 0.078 * amp + 0.035

        spine_rx = 0.14 + 0.08 * amp + breath_wave * 0.028 + 0.05 * stare
        chest_rx = 0.12 + 0.06 * amp + breath_wave * 0.034 + 0.04 * stare
        spine_ry = -pelvis_yaw * 0.40 + 0.06
        chest_ry = -pelvis_yaw * 0.40 - 0.04
        spine_rz = -pelvis_roll * 0.42 - lean * 0.20 + 0.04
        chest_rz = -pelvis_roll * 0.42 - lean * 0.18 - 0.05

        # Eerie jutting head stalk locks onto the walker with broken-neck tilt & Dark Mode head-shake
        hy = max(-0.88, min(0.88, float(head_yaw)))
        hp = max(-0.42, min(0.42, float(head_pitch)))
        hr = max(-0.95, min(0.95, float(head_roll))) + lean * 0.10
        if stare > 0.05:
            hr += math.sin(time * 1.15 + seed_phase) * 0.12 * stare
        # Subtle predatory twitch on the neck stalk even while stalking
        twitch = 0.035 * (math.sin(time * 17.3 + seed_phase) ** 5)
        sy = sp = sr = 0.0
        if shk > 0.01:
            sy = shk * (0.42 * math.sin(time * 131.0 + seed_phase) + 0.26 * math.sin(time * 199.0 + seed_phase * 1.7) + 0.18 * math.cos(time * 83.0 - seed_phase))
            sr = shk * (0.38 * math.sin(time * 157.0 - seed_phase * 1.2) + 0.22 * math.cos(time * 227.0 + seed_phase * 0.6))
            sp = shk * (0.22 * math.cos(time * 119.0 + seed_phase * 2.1) + 0.14 * math.sin(time * 181.0 - seed_phase))
        neck_R = _euler_yxz(rx=hp * 0.45 - 0.12 + sp * 0.25, ry=hy * 0.45 + sy * 0.25 + twitch, rz=hr * 0.40 - lean * 0.12 + sr * 0.25)
        head_R = _euler_yxz(rx=hp * 0.55 - 0.08 + sp * 0.75, ry=hy * 0.55 + sy * 0.75, rz=hr * 0.60 + sr * 0.75)

        # Menacing rhythmic scissor-blade snapping cycle: wide slow draw -> violent SNAP shut!
        if shear_phase is not None:
            u = float(shear_phase) % 1.0
        else:
            snap_freq = 0.58 + 0.52 * amp + 0.30 * stare
            u = ((time * snap_freq + seed_phase * 0.31) % 1.0)
        if u < 0.62:
            t_open = u / 0.62
            shear_open = 0.5 - 0.5 * math.cos(math.pi * t_open)
        elif u < 0.78:
            t_close = (u - 0.62) / 0.16
            shear_open = (1.0 - t_close) ** 2.6
        else:
            shear_open = 0.0

        blade_a_ang = (shear_open - 0.45) * 0.24
        blade_b_ang = -(shear_open - 0.42) * 0.56

        arm_pump = (shear_open - 0.45) * 0.17
        r_uarm_R = _euler_yxz(rx=-arm_pump * 0.65, ry=-arm_pump * 0.95, rz=arm_pump * 0.48)
        r_farm_R = _euler_yxz(rx=arm_pump * 0.55, ry=arm_pump * 0.42, rz=0.0)
        l_uarm_R = _euler_yxz(rx=-arm_pump * 0.55, ry=arm_pump * 0.95, rz=-arm_pump * 0.48)
        l_farm_R = _euler_yxz(rx=arm_pump * 0.55, ry=-arm_pump * 0.42, rz=0.0)

        local_rot = [
            _euler_yxz(rx=0.0, ry=pelvis_yaw, rz=pelvis_roll),
            _euler_yxz(rx=spine_rx, ry=spine_ry, rz=spine_rz),
            _euler_yxz(rx=chest_rx, ry=chest_ry, rz=chest_rz),
            neck_R,
            head_R,
            r_uarm_R,
            r_farm_R,
            l_uarm_R,
            l_farm_R,
            _rot_axis(self.shear_axis, blade_a_ang),
            _rot_axis(self.shear_axis, blade_b_ang),
            _euler_yxz(rx=r_thigh_rx),
            _euler_yxz(rx=r_knee_rx),
            _euler_yxz(rx=l_thigh_rx),
            _euler_yxz(rx=l_knee_rx),
        ]

        return self._fk_to_skin(local_rot, pelvis_bob)

    def _fk_to_skin(self, local_rot: list[np.ndarray], pelvis_bob: float) -> np.ndarray:
        g_rot = [None] * NUM_BONES
        g_pos = [None] * NUM_BONES
        skin = self._skin_tmpl.copy()
        parents = self._parents_list
        offs = self._off_list
        joints = self._joints_list

        for i in range(NUM_BONES):
            p = parents[i]
            if p < 0:
                R = local_rot[i]
                t = offs[i].copy()
                t[1] += pelvis_bob
            else:
                gp = g_rot[p]
                R = gp @ local_rot[i]
                t = g_pos[p] + (gp @ offs[i])
            g_rot[i] = R
            g_pos[i] = t
            skin[i, :3, :3] = R
            skin[i, :3, 3] = t - (R @ joints[i])
        return skin

    def compute_skin_matrices(
        self,
        walk_phase: float,
        walk_amp: float,
        time: float,
        seed_phase: float = 0.0,
        archetype: str = 'killer',
        sprint: float = 0.0,
        airborne: float = 0.0,
        head_yaw: float = 0.0,
        head_pitch: float = 0.0,
        head_roll: float = 0.0,
        staring: float = 0.0,
        peek_lean: float = 0.0,
        head_shake: float = 0.0,
        shear_phase: float | None = None,
    ) -> np.ndarray:
        """Compute (16, 4, 4) float32 skinning matrices ready for GLSL uniform `boneMats[16]`."""
        if self.rig_kind == 'scissors' or archetype == 'scissors':
            return self._compute_scissors_skin_matrices(
                walk_phase=walk_phase,
                walk_amp=walk_amp,
                time=time,
                seed_phase=seed_phase,
                head_yaw=head_yaw,
                head_pitch=head_pitch,
                head_roll=head_roll,
                staring=staring,
                peek_lean=peek_lean,
                head_shake=head_shake,
                shear_phase=shear_phase,
            )

        amp = max(0.0, min(1.0, float(walk_amp)))
        spr = max(0.0, min(1.0, float(sprint)))
        air = max(0.0, min(1.0, float(airborne)))
        stare = max(0.0, min(1.0, float(staring)))
        lean = max(-1.0, min(1.0, float(peek_lean)))
        shk = max(0.0, min(1.0, float(head_shake)))

        is_player = (archetype == 'player')
        is_monster = (archetype == 'monster')
        is_killer = (not is_player and not is_monster)

        # Optional Meshy.ai Animate / Mixamo baked keyframe clip playback (if user placed clips in assets/chars/anims/)
        clip_walk = self.clips.get(f'{archetype}_walk') or self.clips.get('horror_walk' if not is_player else '')
        clip_idle = self.clips.get(f'{archetype}_idle') or self.clips.get('horror_idle' if not is_player else '')
        if not is_player and (clip_walk is not None or clip_idle is not None):
            u_walk = (float(walk_phase) / math.tau) % 1.0
            u_idle = (float(time) / (clip_idle.duration if clip_idle else 3.0) + seed_phase * 0.15) % 1.0
            if clip_walk is not None and clip_idle is not None:
                rw, yw = clip_walk.sample(u_walk)
                ri, yi = clip_idle.sample(u_idle)
                local_rot = [_orthonormalize_rot(ri[b] * (1.0 - amp) + rw[b] * amp) for b in range(NUM_BONES)]
                pelvis_bob = yi * (1.0 - amp) + yw * amp
            elif clip_walk is not None:
                rw, yw = clip_walk.sample(u_walk)
                ident = np.eye(3, dtype=np.float32)
                local_rot = [_orthonormalize_rot(ident * (1.0 - amp) + rw[b] * amp) for b in range(NUM_BONES)]
                pelvis_bob = yw * amp
            else:
                local_rot, pelvis_bob = clip_idle.sample(u_idle)

            # Layer live peek_lean, eye-tracking, broken-neck tilt, and Dark Mode head-shaking cleanly on top!
            if abs(lean) > 0.005:
                local_rot[B_SPINE] = local_rot[B_SPINE] @ _rot_z(-lean * 0.22)
                local_rot[B_CHEST] = local_rot[B_CHEST] @ _rot_z(-lean * 0.20)
            hy = max(-0.98, min(0.98, float(head_yaw)))
            hp = max(-0.48, min(0.48, float(head_pitch)))
            hr = max(-1.08, min(1.08, float(head_roll))) + lean * 0.12
            sy = sp = sr = 0.0
            if shk > 0.01:
                sy = shk * (0.48 * math.sin(time * 137.0 + seed_phase) + 0.30 * math.sin(time * 211.0 + seed_phase * 1.7) + 0.22 * math.cos(time * 89.0 - seed_phase * 0.9))
                sr = shk * (0.44 * math.sin(time * 163.0 - seed_phase * 1.3) + 0.26 * math.cos(time * 239.0 + seed_phase * 0.6))
                sp = shk * (0.28 * math.cos(time * 127.0 + seed_phase * 2.2) + 0.18 * math.sin(time * 197.0 - seed_phase))
            local_rot[B_NECK] = local_rot[B_NECK] @ _euler_yxz(rx=hp * 0.38 + sp * 0.22, ry=hy * 0.40 + sy * 0.22, rz=hr * 0.38 - lean * 0.14 + sr * 0.22)
            local_rot[B_HEAD] = local_rot[B_HEAD] @ _euler_yxz(rx=hp * 0.62 + sp * 0.78, ry=hy * 0.60 + sy * 0.78, rz=hr * 0.62 + sr * 0.78)
            return self._fk_to_skin(local_rot, pelvis_bob)

        # ---- 1. Natural lateral arm hang with GUARANTEED clearance from torso & hips ----
        target_out_rad = math.radians(17.5 if is_player else (16.5 if is_monster else 15.5))
        relax_in = max(0.0, self.rest_arm_rad - target_out_rad)
        swing_clear = math.radians(2.5 + 3.5 * spr) * amp
        r_arm_rz = -(relax_in - swing_clear)
        l_arm_rz = +(relax_in - swing_clear)

        # ---- 2. Archetype-Distinct Locomotion Kinematics ----
        stride_scale = amp * (1.0 - air * 0.65)
        breath_wave = math.sin(time * (1.65 + 0.6 * stare) + seed_phase)

        if is_player:
            # Clean natural human walk / sprint for first-person Goth Girl body
            pL = float(walk_phase)
            pR = pL + math.pi
            hip_swing = (0.38 + 0.22 * spr) * stride_scale
            l_thigh_rx = -(math.sin(pL) * hip_swing + 0.05 * stride_scale)
            r_thigh_rx = -(math.sin(pR) * hip_swing + 0.05 * stride_scale)
            l_knee_rx = _knee_curve(pL) * stride_scale * (1.0 + 0.25 * spr)
            r_knee_rx = _knee_curve(pR) * stride_scale * (1.0 + 0.25 * spr)
            if air > 0.01:
                l_thigh_rx -= 0.36 * air
                r_thigh_rx -= 0.24 * air
                l_knee_rx += 0.58 * air
                r_knee_rx += 0.44 * air
            l_foot_rx = _ankle_curve(pL) * stride_scale
            r_foot_rx = _ankle_curve(pR) * stride_scale

            arm_amp = (0.28 + 0.26 * spr) * stride_scale * 0.85
            l_arm_rx = -(math.sin(pR) * arm_amp)
            r_arm_rx = -(math.sin(pL) * arm_amp)
            l_elbow_rx = -(math.radians(17.0) + (0.30 + 0.32 * spr) * max(0.0, math.sin(pR)) * stride_scale)
            r_elbow_rx = -(math.radians(17.0) + (0.30 + 0.32 * spr) * max(0.0, math.sin(pL)) * stride_scale)
            l_elbow_rz = -math.radians(4.5)
            r_elbow_rz = +math.radians(4.5)

            pelvis_bob = (-math.cos(2.0 * pL) * 0.024 - 0.010) * stride_scale
            pelvis_yaw = math.sin(pL) * 0.075 * stride_scale
            pelvis_roll = math.cos(pL) * 0.042 * stride_scale
            base_lean = 0.02 + 0.08 * spr * stride_scale
            spine_rx = base_lean * 0.55 + breath_wave * 0.012
            chest_rx = base_lean * 0.45 + breath_wave * 0.018
            spine_ry = -pelvis_yaw * 0.55
            chest_ry = -pelvis_yaw * 0.55
            spine_rz = -pelvis_roll * 0.5
            chest_rz = -pelvis_roll * 0.5

        elif is_monster:
            # GROTESQUE BROKEN-BODY HORROR STALK:
            # Asymmetric dragging limp, halting uneven lurch timing, twisted hunched ribcage,
            # and lifeless dead-hanging forward-crooked arms (ZERO cheerful pedestrian arm swing!)
            p_raw = float(walk_phase)
            pL = p_raw + 0.28 * math.sin(2.0 * p_raw)   # halting surge-and-drag lurch cadence!
            pR = pL + math.pi

            # Right leg lunges heavy; Left leg drags stiffly with broken knee & dragging ankle
            r_thigh_rx = -(math.sin(pR) * 0.42 * stride_scale + 0.09 * stride_scale)
            l_thigh_rx = -(math.sin(pL) * 0.22 * stride_scale - 0.04 * stride_scale)
            r_knee_rx = _knee_curve(pR) * 0.96 * stride_scale
            l_knee_rx = (0.14 + _knee_curve(pL) * 0.36) * stride_scale
            r_foot_rx = _ankle_curve(pR) * stride_scale
            l_foot_rx = (0.18 + _ankle_curve(pL) * 0.35) * stride_scale

            # Asymmetric dead-weight / clawing arms hanging forward from hunched shoulders + creepy micro-twitch
            twitch_a = 0.045 * (math.sin(time * 14.3 + seed_phase) ** 5)
            l_arm_rx = -0.34 - 0.08 * math.sin(pR) * stride_scale + twitch_a
            r_arm_rx = -0.18 + 0.06 * math.sin(pL) * stride_scale - twitch_a * 0.6
            # Extra outward shoulder flare so crooked forward arms NEVER intersect ribs
            l_arm_rz -= math.radians(4.5)
            r_arm_rz += math.radians(4.5)
            l_elbow_rx = -(math.radians(38.0) + 0.14 * stride_scale)
            r_elbow_rx = -(math.radians(24.0) + 0.10 * stride_scale)
            l_elbow_rz = -math.radians(7.0)
            r_elbow_rz = +math.radians(6.0)

            # Heavy uneven limping pelvis dip & deformed twisted hunched upper body
            pelvis_bob = (-0.032 - math.sin(pR) * 0.036) * stride_scale
            pelvis_yaw = (0.09 + math.sin(pR) * 0.11) * stride_scale
            pelvis_roll = 0.085 + math.cos(pR) * 0.085 * stride_scale
            base_lean = 0.38 + 0.07 * stare
            spine_rx = 0.21 + breath_wave * 0.022 + 0.04 * stride_scale
            chest_rx = 0.20 + breath_wave * 0.028 + 0.03 * stare
            spine_ry = -pelvis_yaw * 0.35 - 0.10
            chest_ry = -pelvis_yaw * 0.35 + 0.14
            spine_rz = -pelvis_roll * 0.35 + 0.11
            chest_rz = -pelvis_roll * 0.35 - 0.14

        else:
            # COLD UNCANNY KILLER STALK (Michael Myers / The Strangers):
            # Eerily rigid immobile upper body, heavy dead-still arms pinned at sides (NO jogging swing!),
            # slow gliding mechanical strides with unblinking head lock!
            pL = float(walk_phase)
            pR = pL + math.pi
            hip_swing = 0.30 * stride_scale
            l_thigh_rx = -(math.sin(pL) * hip_swing + 0.03 * stride_scale)
            r_thigh_rx = -(math.sin(pR) * hip_swing + 0.03 * stride_scale)
            l_knee_rx = _knee_curve(pL) * 0.72 * stride_scale
            r_knee_rx = _knee_curve(pR) * 0.72 * stride_scale
            l_foot_rx = _ankle_curve(pL) * 0.70 * stride_scale
            r_foot_rx = _ankle_curve(pR) * 0.70 * stride_scale

            # Dead-still hanging arms (only tiny 0.035 inertial drag — utterly unnerving!)
            l_arm_rx = -(math.sin(pR) * 0.035 * stride_scale) - 0.04
            r_arm_rx = -(math.sin(pL) * 0.035 * stride_scale) - 0.02
            l_elbow_rx = -math.radians(9.0)
            r_elbow_rx = -math.radians(11.0)
            l_elbow_rz = -math.radians(4.5)
            r_elbow_rz = +math.radians(4.5)

            pelvis_bob = (-math.cos(2.0 * pL) * 0.008 - 0.004) * stride_scale
            pelvis_yaw = math.sin(pL) * 0.030 * stride_scale
            pelvis_roll = math.cos(pL) * 0.018 * stride_scale
            base_lean = 0.04 + 0.03 * stare
            spine_rx = base_lean * 0.55 + breath_wave * 0.008
            chest_rx = base_lean * 0.45 + breath_wave * 0.010
            spine_ry = -pelvis_yaw * 0.60
            chest_ry = -pelvis_yaw * 0.60
            spine_rz = -pelvis_roll * 0.5
            chest_rz = -pelvis_roll * 0.5

        # Subtle breathing float on shoulders + extra arm clearance when leaning laterally around a tree
        idle_float = breath_wave * (0.018 if is_player else 0.014) * (1.0 - stride_scale * 0.6)
        lean_clear = abs(lean) * 0.065
        r_arm_rz += idle_float + lean_clear
        l_arm_rz -= idle_float + lean_clear

        # Lateral upper-body tree-peek lean (+lean leans character right/+X, -lean left/-X)
        spine_rz -= lean * 0.22
        chest_rz -= lean * 0.20

        # ---- 5. Neck & Head orientation (broken-neck tilts up to 62 deg + Dark Mode Silent Hill head-shake!) ----
        hy = max(-0.98, min(0.98, float(head_yaw)))
        hp = max(-0.48, min(0.48, float(head_pitch)))
        hr = max(-1.08, min(1.08, float(head_roll))) + lean * 0.12
        if stare > 0.05:
            hr += math.sin(time * 0.85 + seed_phase) * 0.08 * stare

        sy = sp = sr = 0.0
        if shk > 0.01:
            sy = shk * (0.48 * math.sin(time * 137.0 + seed_phase) + 0.30 * math.sin(time * 211.0 + seed_phase * 1.7) + 0.22 * math.cos(time * 89.0 - seed_phase * 0.9))
            sr = shk * (0.44 * math.sin(time * 163.0 - seed_phase * 1.3) + 0.26 * math.cos(time * 239.0 + seed_phase * 0.6))
            sp = shk * (0.28 * math.cos(time * 127.0 + seed_phase * 2.2) + 0.18 * math.sin(time * 197.0 - seed_phase))

        neck_R = _euler_yxz(
            rx=hp * 0.38 - base_lean * 0.48 + sp * 0.22,
            ry=hy * 0.40 + sy * 0.22,
            rz=hr * 0.38 - lean * 0.14 + sr * 0.22,
        )
        head_R = _euler_yxz(
            rx=hp * 0.62 - base_lean * 0.48 + sp * 0.78,
            ry=hy * 0.60 + sy * 0.78,
            rz=hr * 0.62 + sr * 0.78,
        )

        local_rot = [
            _euler_yxz(rx=0.0, ry=pelvis_yaw, rz=pelvis_roll),
            _euler_yxz(rx=spine_rx, ry=spine_ry, rz=spine_rz),
            _euler_yxz(rx=chest_rx, ry=chest_ry, rz=chest_rz),
            neck_R,
            head_R,
            _euler_yxz(rx=l_arm_rx, ry=0.0, rz=l_arm_rz),
            _euler_yxz(rx=l_elbow_rx, ry=0.0, rz=l_elbow_rz),
            _euler_yxz(rx=r_arm_rx, ry=0.0, rz=r_arm_rz),
            _euler_yxz(rx=r_elbow_rx, ry=0.0, rz=r_elbow_rz),
            _euler_yxz(rx=l_thigh_rx, ry=0.0, rz=0.0),
            _euler_yxz(rx=l_knee_rx, ry=0.0, rz=0.0),
            _euler_yxz(rx=l_foot_rx, ry=0.0, rz=0.0),
            _euler_yxz(rx=r_thigh_rx, ry=0.0, rz=0.0),
            _euler_yxz(rx=r_knee_rx, ry=0.0, rz=0.0),
            _euler_yxz(rx=r_foot_rx, ry=0.0, rz=0.0),
        ]

        return self._fk_to_skin(local_rot, pelvis_bob)
