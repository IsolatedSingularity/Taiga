"""Biomechanical 15-bone hierarchical skeletal pose solver for Taiga characters.

Drives both the first-person Goth Girl player body and the 3 roaming horror figures
with authentic human gait kinematics:
  - Guaranteed lateral arm clearance (arms hang relaxed ~12 deg outward from vertical,
    NEVER intersecting inside torso or hips at idle, walk, sprint, or stare!)
  - Double-peak physiological knee flexion (stance shock absorption + ~54 deg swing clearance)
  - Contralateral shoulder pitch & dynamic elbow flexion (18..42 deg)
  - Pelvis vertical bob + pelvic yaw + thoracic counter-rotation + gentle idle breathing
  - Dark-mode staring head tracking (smooth neck/head yaw, pitch & eerie subtle tilt)
"""
from __future__ import annotations
import math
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
    """Compose local joint rotation R = Ry * Rx * Rz."""
    R = np.eye(3, dtype=np.float32)
    if ry != 0.0:
        R = R @ _rot_y(ry)
    if rx != 0.0:
        R = R @ _rot_x(rx)
    if rz != 0.0:
        R = R @ _rot_z(rz)
    return R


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


def _knee_curve(phase: float) -> float:
    """Biomechanical human knee flexion angle in radians (always >= 0, bends backward!).

    phase=0 corresponds to heel-strike of this leg, phase=pi to toe-off / swing start.
    Produces authentic double-peak flexion:
      - Small shock-absorption bend (~10 deg) just after heel-strike
      - Near extension (~3 deg) at mid-stance
      - Smooth deep swing clearance (~54 deg) during mid-swing so feet clear the snow!
    """
    u = (phase % math.tau) / math.tau  # normalized 0..1 gait cycle
    # Stance shock absorption bump around u ~ 0.12
    load = math.exp(-((u - 0.12) / 0.095) ** 2) * 0.18
    # Primary swing clearance peak around u ~ 0.68
    swing = math.exp(-((u - 0.68) / 0.165) ** 2) * 0.94
    return 0.04 + load + swing


def _ankle_curve(phase: float) -> float:
    """Ankle pitch angle in radians (negative = dorsiflexion toe-up, positive = toe-off push)."""
    u = (phase % math.tau) / math.tau
    heel_up = -0.14 * math.exp(-((u - 0.02) / 0.08) ** 2)
    toe_push = +0.26 * math.exp(-((u - 0.52) / 0.11) ** 2)
    swing_clear = -0.12 * math.exp(-((u - 0.72) / 0.14) ** 2)
    return heel_up + toe_push + swing_clear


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
    ):
        self.joints = np.asarray(joints, dtype=np.float32).reshape(NUM_BONES, 3)
        self.parents = np.asarray(parents, dtype=np.int32).reshape(NUM_BONES)
        self.rest_arm_rad = float(rest_arm_rad)
        self.torso_half_w = float(torso_half_w)
        self.height = float(height)
        self.rig_kind = str(rig_kind or 'humanoid')
        if shear_axis is not None:
            sa = np.asarray(shear_axis, dtype=np.float32).reshape(3)
            sn = float(np.linalg.norm(sa))
            self.shear_axis = (sa / sn) if sn > 1e-5 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        else:
            self.shear_axis = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        # Precompute parent-relative bind offsets
        self.local_off = np.zeros((NUM_BONES, 3), dtype=np.float32)
        for i in range(NUM_BONES):
            p = int(self.parents[i])
            self.local_off[i] = self.joints[i] if p < 0 else (self.joints[i] - self.joints[p])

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
    ) -> np.ndarray:
        """Dedicated 15-bone animation solver for the towering Scissor creature (roam_scissors).

        Topological bone map matching source/tools/import_psx_chars.py:
          0: Root/Pelvis, 1: LowerSpine, 2: UpperChest, 3: NeckStalk, 4: HeadTip,
          5: R_UpperArm, 6: R_Forearm, 7: L_UpperArm, 8: L_Forearm,
          9: ScissorBladeA (+ loops), 10: ScissorBladeB (moving cutting jaw),
          11: R_Thigh, 12: R_Shin, 13: L_Thigh, 14: L_Shin
        """
        amp = max(0.0, min(1.0, float(walk_amp)))
        stare = max(0.0, min(1.0, float(staring)))

        # Heavy stalking gait: slow deliberate leg swing with clear knee bend
        pR = float(walk_phase)
        pL = pR + math.pi
        hip_swing = 0.34 * amp
        r_thigh_rx = -(math.sin(pR) * hip_swing + 0.04 * amp)
        l_thigh_rx = -(math.sin(pL) * hip_swing + 0.04 * amp)
        r_knee_rx = _knee_curve(pR) * 0.85 * amp
        l_knee_rx = _knee_curve(pL) * 0.85 * amp

        # Looming hunched breathing & heavy gait sway
        breath_wave = math.sin(time * (1.25 + 0.55 * stare) + seed_phase)
        pelvis_bob = (-math.cos(2.0 * pR) * 0.032 - 0.012) * amp
        pelvis_yaw = math.sin(pR) * 0.085 * amp
        pelvis_roll = math.cos(pR) * 0.055 * amp

        spine_rx = 0.05 * amp + breath_wave * 0.024 + 0.04 * stare
        chest_rx = 0.04 * amp + breath_wave * 0.030 + 0.03 * stare
        spine_ry = -pelvis_yaw * 0.45
        chest_ry = -pelvis_yaw * 0.45

        # Eerie extended head stalk locks onto the walker and tilts unnaturally when staring
        hy = max(-0.80, min(0.80, float(head_yaw)))
        hp = max(-0.38, min(0.38, float(head_pitch)))
        hr = max(-0.32, min(0.32, float(head_roll)))
        if stare > 0.05:
            hr += math.sin(time * 0.95 + seed_phase) * 0.11 * stare
        neck_R = _euler_yxz(rx=hp * 0.45, ry=hy * 0.45, rz=hr * 0.40)
        head_R = _euler_yxz(rx=hp * 0.55, ry=hy * 0.55, rz=hr * 0.60)

        # Menacing rhythmic scissor-blade snapping cycle!
        # Sharp asymmetric shear wave: draws blades open slowly, snaps cleanly shut!
        snap_freq = 0.52 + 0.48 * amp + 0.28 * stare
        u = ((time * snap_freq + seed_phase * 0.31) % 1.0)
        if u < 0.62:
            # Slow dreadful opening draw (0 -> 1)
            t_open = u / 0.62
            shear_open = 0.5 - 0.5 * math.cos(math.pi * t_open)
        elif u < 0.78:
            # Sharp sudden metallic SNAP shut! (1 -> 0)
            t_close = (u - 0.62) / 0.16
            shear_open = (1.0 - t_close) ** 2.2
        else:
            # Tense brief pause while blades rest pinched tight
            shear_open = 0.0

        # Pivot blades cleanly around exact baked shear plane normal `self.shear_axis`
        # Keep blade A subtle (+/-7 deg) so handle rings stay docked with skeletal arms,
        # while blade B cuts dramatically wider (-16..+14 deg) across the shear plane!
        blade_a_ang = (shear_open - 0.45) * 0.20
        blade_b_ang = -(shear_open - 0.42) * 0.48

        # Mechanical/skeletal arms pump subtly in lockstep with the giant scissor handles
        arm_pump = (shear_open - 0.45) * 0.14
        r_uarm_R = _euler_yxz(rx=-arm_pump * 0.6, ry=-arm_pump * 0.9, rz=arm_pump * 0.45)
        r_farm_R = _euler_yxz(rx=arm_pump * 0.5, ry=arm_pump * 0.4, rz=0.0)
        l_uarm_R = _euler_yxz(rx=-arm_pump * 0.5, ry=arm_pump * 0.9, rz=-arm_pump * 0.45)
        l_farm_R = _euler_yxz(rx=arm_pump * 0.5, ry=-arm_pump * 0.4, rz=0.0)

        local_rot = [np.eye(3, dtype=np.float32) for _ in range(NUM_BONES)]
        local_rot[0] = _euler_yxz(rx=0.0, ry=pelvis_yaw, rz=pelvis_roll)
        local_rot[1] = _euler_yxz(rx=spine_rx, ry=spine_ry, rz=-pelvis_roll * 0.45)
        local_rot[2] = _euler_yxz(rx=chest_rx, ry=chest_ry, rz=-pelvis_roll * 0.45)
        local_rot[3] = neck_R
        local_rot[4] = head_R
        local_rot[5] = r_uarm_R
        local_rot[6] = r_farm_R
        local_rot[7] = l_uarm_R
        local_rot[8] = l_farm_R
        local_rot[9] = _rot_axis(self.shear_axis, blade_a_ang)
        local_rot[10] = _rot_axis(self.shear_axis, blade_b_ang)
        local_rot[11] = _euler_yxz(rx=r_thigh_rx)
        local_rot[12] = _euler_yxz(rx=r_knee_rx)
        local_rot[13] = _euler_yxz(rx=l_thigh_rx)
        local_rot[14] = _euler_yxz(rx=l_knee_rx)

        g_rot = [None] * NUM_BONES
        g_pos = [None] * NUM_BONES
        skin = np.zeros((16, 4, 4), dtype=np.float32)
        for i in range(16):
            skin[i] = np.eye(4, dtype=np.float32)

        for i in range(NUM_BONES):
            p = int(self.parents[i])
            if p < 0:
                R = local_rot[i]
                t = self.local_off[i] + np.array([0.0, pelvis_bob, 0.0], dtype=np.float32)
            else:
                R = g_rot[p] @ local_rot[i]
                t = g_pos[p] + (g_rot[p] @ self.local_off[i])
            g_rot[i] = R
            g_pos[i] = t

            M = np.eye(4, dtype=np.float32)
            M[:3, :3] = R
            M[:3, 3] = t - (R @ self.joints[i])
            skin[i] = M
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
    ) -> np.ndarray:
        """Compute (16, 4, 4) float32 skinning matrices ready for GLSL uniform `boneMats[16]`.

        Coordinate convention (Taiga model space): +X right, +Y up, +Z forward.
        Rotation signs for downward-hanging limbs (0, -L, 0):
          - Rx < 0 swings limb FORWARD (+Z);  Rx > 0 swings limb BACKWARD (-Z)
          - Knee flexion (bends shin backward): Rx > 0
          - Elbow flexion (bends forearm forward): Rx < 0
          - Right arm (+X): Rz > 0 abducts OUTWARD (+X); Rz < 0 adducts inward toward torso
          - Left arm  (-X): Rz < 0 abducts OUTWARD (-X); Rz > 0 adducts inward toward torso
        """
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
            )

        amp = max(0.0, min(1.0, float(walk_amp)))
        spr = max(0.0, min(1.0, float(sprint)))
        air = max(0.0, min(1.0, float(airborne)))
        stare = max(0.0, min(1.0, float(staring)))

        # Archetype posture flavor
        is_player = (archetype == 'player')
        is_monster = (archetype == 'monster')

        # ---- 1. Natural lateral arm hang with GUARANTEED clearance from torso & hips ----
        # Target upper-arm abduction angle from vertical so arms hang naturally outside ribs/hips (0 clipping!)
        target_out_rad = math.radians(17.5 if is_player else (14.5 if is_monster else 16.5))
        # Positive `relax` pulls A-pose arms gently down toward sides ONLY until target_out_rad
        relax_in = max(0.0, self.rest_arm_rad - target_out_rad)
        # Small extra outward clearance during sprinting or brisk arm swing
        swing_clear = math.radians(2.5 + 3.5 * spr) * amp
        # Right arm: negative Rz pulls inward toward torso, positive Rz pushes outward
        r_arm_rz = -(relax_in - swing_clear)
        # Left arm: positive Rz pulls inward toward torso, negative Rz pushes outward
        l_arm_rz = +(relax_in - swing_clear)

        # ---- 2. Gait phase (Left leg phase = walk_phase, Right leg = walk_phase + pi) ----
        pL = float(walk_phase)
        pR = pL + math.pi

        stride_scale = amp * (1.0 - air * 0.65)
        hip_swing = (0.38 + 0.22 * spr) * stride_scale
        # Asymmetric thigh swing: slightly stronger forward reach than backward push
        l_thigh_rx = -(math.sin(pL) * hip_swing + 0.05 * stride_scale)
        r_thigh_rx = -(math.sin(pR) * hip_swing + 0.05 * stride_scale)

        # Biomechanical knee flexion (always >= 0 -> bends cleanly backward!)
        l_knee_rx = _knee_curve(pL) * stride_scale * (1.0 + 0.25 * spr)
        r_knee_rx = _knee_curve(pR) * stride_scale * (1.0 + 0.25 * spr)

        # Airborne jump knee tuck (for first-person player jump!)
        if air > 0.01:
            l_thigh_rx -= 0.36 * air
            r_thigh_rx -= 0.24 * air
            l_knee_rx += 0.58 * air
            r_knee_rx += 0.44 * air

        l_foot_rx = _ankle_curve(pL) * stride_scale
        r_foot_rx = _ankle_curve(pR) * stride_scale

        # ---- 3. Contralateral arm swing + physiological elbow flexion ----
        # Left arm swings FORWARD when Right leg swings forward (sin(pR) = -sin(pL))
        arm_amp = (0.28 + 0.26 * spr) * stride_scale
        if is_player:
            arm_amp *= 0.85  # crisp natural camera-person arm swing visible in peripheral look-down
        l_arm_rx = -(math.sin(pR) * arm_amp)
        r_arm_rx = -(math.sin(pL) * arm_amp)

        # Physiological elbow bend (ALWAYS negative Rx -> bends forward, never backward!):
        # Resting arms hang with ~16 deg natural slight bend; flexing to ~38-48 deg on forward swing!
        base_elbow = math.radians(17.0 if not is_monster else 26.0)
        l_fwd = max(0.0, math.sin(pR))
        r_fwd = max(0.0, math.sin(pL))
        l_elbow_rx = -(base_elbow + (0.30 + 0.32 * spr) * l_fwd * stride_scale)
        r_elbow_rx = -(base_elbow + (0.30 + 0.32 * spr) * r_fwd * stride_scale)
        # Keep forearms subtly angled outward (~4.5 deg) so hands never brush thighs/jacket/corset
        l_elbow_rz = -math.radians(4.5)
        r_elbow_rz = +math.radians(4.5)

        # ---- 4. Pelvis bob, pelvic yaw/drop, thoracic counter-twist, breathing & posture ----
        breath_wave = math.sin(time * (1.65 + 0.6 * stare) + seed_phase)
        # Double-bump center-of-mass bob: lifts at mid-stance, dips smoothly at double-support
        pelvis_bob = (-math.cos(2.0 * pL) * 0.024 - 0.010) * stride_scale
        pelvis_yaw = math.sin(pL) * 0.075 * stride_scale
        pelvis_roll = math.cos(pL) * 0.042 * stride_scale

        # Forward lean: slight energetic lean when sprinting, subtle eerie hunch for monster
        base_lean = (0.14 if is_monster else 0.02) + 0.08 * spr * stride_scale + 0.04 * stare
        spine_rx = base_lean * 0.55 + breath_wave * 0.012
        chest_rx = base_lean * 0.45 + breath_wave * 0.018
        # Thoracic counter-rotation cancels pelvis yaw so shoulders & head look forward cleanly
        spine_ry = -pelvis_yaw * 0.55
        chest_ry = -pelvis_yaw * 0.55

        # Subtle breathing float on shoulders when standing still or staring
        idle_float = breath_wave * 0.020 * (1.0 - stride_scale * 0.6)
        r_arm_rz += idle_float
        l_arm_rz -= idle_float

        # ---- 5. Neck & Head orientation (staring creatures track the player's eyes!) ----
        hy = max(-0.95, min(0.95, float(head_yaw)))
        hp = max(-0.45, min(0.45, float(head_pitch)))
        hr = max(-0.35, min(0.35, float(head_roll)))
        # Subtle uncanny micro-sway while staring motionless in Dark Mode
        if stare > 0.05:
            hr += math.sin(time * 0.85 + seed_phase) * 0.08 * stare

        neck_R = _euler_yxz(rx=hp * 0.38 - base_lean * 0.45, ry=hy * 0.40, rz=hr * 0.35)
        head_R = _euler_yxz(rx=hp * 0.62 - base_lean * 0.45, ry=hy * 0.60, rz=hr * 0.65)

        local_rot = [np.eye(3, dtype=np.float32) for _ in range(NUM_BONES)]
        local_rot[B_HIPS] = _euler_yxz(rx=0.0, ry=pelvis_yaw, rz=pelvis_roll)
        local_rot[B_SPINE] = _euler_yxz(rx=spine_rx, ry=spine_ry, rz=-pelvis_roll * 0.5)
        local_rot[B_CHEST] = _euler_yxz(rx=chest_rx, ry=chest_ry, rz=-pelvis_roll * 0.5)
        local_rot[B_NECK] = neck_R
        local_rot[B_HEAD] = head_R
        local_rot[B_L_UARM] = _euler_yxz(rx=l_arm_rx, ry=0.0, rz=l_arm_rz)
        local_rot[B_L_FARM] = _euler_yxz(rx=l_elbow_rx, ry=0.0, rz=l_elbow_rz)
        local_rot[B_R_UARM] = _euler_yxz(rx=r_arm_rx, ry=0.0, rz=r_arm_rz)
        local_rot[B_R_FARM] = _euler_yxz(rx=r_elbow_rx, ry=0.0, rz=r_elbow_rz)
        local_rot[B_L_THIGH] = _euler_yxz(rx=l_thigh_rx, ry=0.0, rz=0.0)
        local_rot[B_L_SHIN] = _euler_yxz(rx=l_knee_rx, ry=0.0, rz=0.0)
        local_rot[B_L_FOOT] = _euler_yxz(rx=l_foot_rx, ry=0.0, rz=0.0)
        local_rot[B_R_THIGH] = _euler_yxz(rx=r_thigh_rx, ry=0.0, rz=0.0)
        local_rot[B_R_SHIN] = _euler_yxz(rx=r_knee_rx, ry=0.0, rz=0.0)
        local_rot[B_R_FOOT] = _euler_yxz(rx=r_foot_rx, ry=0.0, rz=0.0)

        # ---- 6. Forward kinematics: G_pose[i] and skinning matrix M_skin[i] = G_pose[i] * T(-joints[i]) ----
        g_rot = [None] * NUM_BONES
        g_pos = [None] * NUM_BONES
        skin = np.zeros((16, 4, 4), dtype=np.float32)
        for i in range(16):
            skin[i] = np.eye(4, dtype=np.float32)

        for i in range(NUM_BONES):
            p = int(self.parents[i])
            if p < 0:
                R = local_rot[i]
                t = self.local_off[i] + np.array([0.0, pelvis_bob, 0.0], dtype=np.float32)
            else:
                R = g_rot[p] @ local_rot[i]
                t = g_pos[p] + (g_rot[p] @ self.local_off[i])
            g_rot[i] = R
            g_pos[i] = t

            # M_skin * v = R * (v - bind_joint) + t = R * v + (t - R * bind_joint)
            M = np.eye(4, dtype=np.float32)
            M[:3, :3] = R
            M[:3, 3] = t - (R @ self.joints[i])
            skin[i] = M

        return skin
