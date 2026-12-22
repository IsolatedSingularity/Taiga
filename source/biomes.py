"""Four distinct winter biomes with shared CPU/GPU terrain math, shelter and surface queries.

Archived v8 brutalist concrete megastructures are preserved in Archive/monuments-v8/.
"""
from __future__ import annotations
import math
import numpy as np
from world import dune_height

LAKE_LEVEL = -1.6

BIOME_LABELS = (
    'Boreal Taiga',
    'Frozen Lake',
    'Alpine Ridge',
    'Timber Outpost',
)

BIOME_DESCRIPTIONS = (
    'Snow-laden spruce woods and glades.',
    'Black glacial ice and ringed peaks.',
    'Wind-scoured high pass and ridges.',
    'Sheltered timber eaves and lantern.',
)

# Outpost shelter footprint in world XZ (centered near origin in biome 3).
# Open front faces +Z so player sees the glowing timber shelter from spawn at (0, -26).
OUTPOST_CENTER = np.array([0.0, 0.0], dtype=float)
OUTPOST_HALF_W = 4.2
OUTPOST_HALF_D = 3.6
OUTPOST_WALL_T = 0.45
OUTPOST_ROOF_H = 4.6
OUTPOST_EAVE_W = 5.4
OUTPOST_EAVE_D = 5.2
LANTERN_POS_LOCAL = np.array([0.0, 2.75, 2.85], dtype=float)


def _fract(x):
    return x - np.floor(x)


def _smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _hash21(px, pz):
    qx = np.float32(px) * np.float32(123.34)
    qx = qx - np.floor(qx)
    qz = np.float32(pz) * np.float32(456.21)
    qz = qz - np.floor(qz)
    d = qx * (qx + np.float32(45.32)) + qz * (qz + np.float32(45.32))
    qx = qx + d
    qz = qz + d
    prod = qx * qz
    return (prod - np.floor(prod)).astype(float)


def _value_noise(px, pz):
    ix = np.floor(px)
    iz = np.floor(pz)
    fx = px - ix
    fz = pz - iz
    fx = fx * fx * (3.0 - 2.0 * fx)
    fz = fz * fz * (3.0 - 2.0 * fz)
    a = _hash21(ix, iz)
    b = _hash21(ix + 1.0, iz)
    c = _hash21(ix, iz + 1.0)
    d = _hash21(ix + 1.0, iz + 1.0)
    return (a * (1.0 - fx) + b * fx) * (1.0 - fz) + (c * (1.0 - fx) + d * fx) * fz


def _mountain_ring(x, z, inner_r, outer_r, peak_h):
    r = np.hypot(x, z)
    mask = _smoothstep(inner_r, outer_r, r)
    if np.ndim(mask) == 0 and float(mask) <= 1e-4:
        return 0.0
    a = np.arctan2(z, x)
    ridge1 = np.abs(np.sin(a * 3.0 + 0.4) + 0.55 * np.cos(a * 7.0 - 1.1) + 0.35 * np.sin(a * 13.0 + 2.2))
    ridge2 = (
        _value_noise(x * 0.0032, z * 0.0032)
        + 0.5 * _value_noise(x * 0.0075 + 17.3, z * 0.0075 + 17.3)
        + 0.25 * _value_noise(x * 0.016 - 9.1, z * 0.016 - 9.1)
    )
    peaks = np.power(np.clip(ridge1 * 0.32 + ridge2 * 0.48, 0.0, 1.6), 1.45)
    return mask * peak_h * peaks


def biome_macro_height(x, z, biome_id: int):
    """Exact CPU mirror of biomeMacroHeight() in biome_terrain.glsl."""
    x_arr = np.asarray(x, dtype=float)
    z_arr = np.asarray(z, dtype=float)
    base = dune_height(x_arr, z_arr)
    r = np.hypot(x_arr, z_arr)
    if biome_id == 0:
        rolling = base * 0.82 + np.sin(x_arr * 0.0085) * np.cos(z_arr * 0.0075) * 4.2 + np.sin((x_arr + z_arr) * 0.0042) * 5.5
        clear_flat = 1.0 - 0.65 * np.exp(-(x_arr * x_arr + z_arr * z_arr) / (95.0 * 95.0))
        out = rolling * clear_flat + _mountain_ring(x_arr, z_arr, 460.0, 1650.0, 195.0)
    elif biome_id == 1:
        angle = np.arctan2(z_arr, x_arr)
        shore_r = 215.0 + 26.0 * np.sin(angle * 2.0 + 0.5) + 18.0 * np.cos(angle * 3.0 - 0.9) + 12.0 * np.sin(angle * 5.0 + 1.7)
        shore_t = _smoothstep(shore_r - 28.0, shore_r + 62.0, r)
        lake_bed = -4.2 + 0.6 * base
        bank = base * 0.95 + 3.8 + _smoothstep(shore_r + 25.0, shore_r + 220.0, r) * 14.0
        out = lake_bed * (1.0 - shore_t) + bank * shore_t + _mountain_ring(x_arr, z_arr, 340.0, 1350.0, 275.0)
    elif biome_id == 2:
        spine = np.exp(-((x_arr - np.sin(z_arr * 0.0055) * 65.0) / 135.0) ** 2)
        pass_y = 18.0 * spine + np.sin(z_arr * 0.0045) * 14.0 + np.cos(x_arr * 0.0062) * 11.0
        crag = np.abs(_value_noise(x_arr * 0.011 + 4.2, z_arr * 0.011 + 4.2) - 0.5) * 2.0
        valley = -24.0 * (1.0 - spine)
        out = pass_y + valley + base * 1.15 + crag * 12.0 * (1.0 - 0.55 * spine) + _mountain_ring(x_arr, z_arr, 380.0, 1550.0, 340.0)
    else:
        pad = 1.0 - np.exp(-(x_arr * x_arr + z_arr * z_arr) / (32.0 * 32.0))
        glade = base * 0.72 + np.sin(x_arr * 0.007 - 1.1) * np.cos(z_arr * 0.008 + 0.4) * 6.5
        bowl = _smoothstep(65.0, 360.0, r) * 16.0
        out = glade * pad + bowl + _mountain_ring(x_arr, z_arr, 420.0, 1500.0, 220.0)
    return float(out) if np.ndim(x) == 0 and np.ndim(z) == 0 else out


def is_on_ice(x, z, biome_id: int):
    if biome_id != 1:
        return False if (np.ndim(x) == 0 and np.ndim(z) == 0) else np.zeros_like(np.asarray(x), dtype=bool)
    h = biome_macro_height(x, z, 1)
    return (h < LAKE_LEVEL + 0.06) if np.ndim(h) > 0 else bool(h < LAKE_LEVEL + 0.06)


def is_on_outpost_deck(x: float, z: float, biome_id: int) -> bool:
    if biome_id != 3:
        return False
    return abs(x) <= OUTPOST_HALF_W + 0.6 and -OUTPOST_HALF_D - 0.2 <= z <= OUTPOST_HALF_D + 2.2


def outpost_base_y() -> float:
    return float(biome_macro_height(0.0, 0.0, 3))


def lantern_world_pos(biome_id: int) -> np.ndarray:
    if biome_id != 3:
        return np.array([0.0, -9999.0, 0.0], dtype='f4')
    base = outpost_base_y()
    return np.array([LANTERN_POS_LOCAL[0], base + 0.22 + LANTERN_POS_LOCAL[1], LANTERN_POS_LOCAL[2]], dtype='f4')


def hearth_world_pos(biome_id: int) -> np.ndarray:
    if biome_id != 3:
        return np.array([0.0, -9999.0, 0.0], dtype='f4')
    base = outpost_base_y()
    return np.array([0.0, base + 0.36, 3.35], dtype='f4')


def radio_world_pos(biome_id: int) -> np.ndarray:
    if biome_id != 3:
        return np.array([0.0, -9999.0, 0.0], dtype='f4')
    base = outpost_base_y()
    return np.array([-1.65, base + 0.88, -OUTPOST_HALF_D + 0.68], dtype='f4')


def is_on_lake_dock(x: float, z: float, biome_id: int) -> bool:
    if biome_id != 1:
        return False
    return 9.4 <= x <= 12.6 and -216.2 <= z <= -205.2


# One uncanny crimson Red Tree placed further out (~76..108 m from spawn) and partially obscured
# by pines, coves, or alpine ridges so you discover it while exploring rather than on frame 1!
RED_TREE_XZ = {
    0: (-48.0, 46.0),     # Boreal Taiga (~80m NW): half-hidden deep inside dense spruce groves
    1: (96.0, -182.0),    # Frozen Lake (~102m E): tucked on a far snowy cove shore across the black ice
    2: (54.0, 34.0),      # Alpine Ridge (~96m NE): perched behind a high rocky ridge shoulder
    3: (-62.0, -44.0),    # Timber Outpost (~93m NW): deep in the dark woods far behind the cabin
}


def red_tree_world_pos(biome_id: int) -> np.ndarray:
    """World-space trunk base (x, y, z) of the biome's uncanny Red Tree."""
    rx, rz = RED_TREE_XZ.get(biome_id, RED_TREE_XZ[0])
    ry = float(biome_macro_height(rx, rz, biome_id))
    if biome_id == 1:
        # Ensure Frozen Lake Red Tree stands firmly on snowy shoreline above the ice!
        while ry < LAKE_LEVEL + 0.55:
            rz -= 2.2
            ry = float(biome_macro_height(rx, rz, 1))
    return np.array([rx, ry - 0.15, rz], dtype='f4')


def walkable_height(x, z, biome_id: int, snow_micro_fn=None):
    """Ground elevation including ice sheet, lake dock, and Timber Outpost slate floor."""
    macro = biome_macro_height(x, z, biome_id)
    micro = snow_micro_fn(x, z) * 0.28 if snow_micro_fn is not None else 0.0
    if biome_id == 1:
        on_ice = np.asarray(macro) < LAKE_LEVEL + 0.02
        snow_y = macro + micro
        out = np.where(on_ice, LAKE_LEVEL, np.maximum(LAKE_LEVEL, snow_y))
        if np.ndim(x) == 0 and np.ndim(z) == 0:
            if is_on_lake_dock(float(x), float(z), 1):
                return max(float(out), LAKE_LEVEL + 0.44)
            return float(out)
        return out
    out = macro + micro
    if biome_id == 3 and np.ndim(x) == 0 and np.ndim(z) == 0:
        if is_on_outpost_deck(float(x), float(z), 3):
            deck_y = outpost_base_y() + 0.22
            return max(float(out), deck_y)
    return float(out) if np.ndim(x) == 0 and np.ndim(z) == 0 else out


def shelter_factor(x: float, y: float, z: float, biome_id: int, tree_canopy: float = 0.0) -> float:
    """Returns 0..1 shelter against wind and precipitation."""
    if biome_id == 3:
        base = outpost_base_y()
        if y < base + OUTPOST_ROOF_H + 0.5:
            sx = max(0.0, min(1.0, (OUTPOST_EAVE_W - abs(x)) / 1.4))
            sz = max(0.0, min(1.0, (OUTPOST_EAVE_D - abs(z - 0.5)) / 1.4))
            roof = sx * sz
            if roof > 0.01:
                return min(0.96, max(roof * 0.96, tree_canopy * 0.45))
    return min(0.55, tree_canopy * 0.45)


def surface_kind(x: float, z: float, biome_id: int) -> str:
    """Returns 'ice', 'wood', or 'snow' for footstep acoustics & footprint stamping."""
    if biome_id == 3 and is_on_outpost_deck(x, z, 3):
        return 'wood'
    if biome_id == 1 and is_on_lake_dock(x, z, 1):
        return 'wood'
    if biome_id == 1 and is_on_ice(x, z, 1):
        return 'ice'
    return 'snow'


def spawn_view(biome_id: int):
    """Curated opening (x, z, yaw, pitch) for each winter biome."""
    if biome_id == 0:
        # Boreal Taiga: forest clearing looking through towering snow-laden spruces toward distant peaks
        return (0.0, -18.0, 0.08, 0.06)
    if biome_id == 1:
        # Frozen Lake: snowy shoreline looking straight out across the black glacial ice to ringed peaks
        return (0.0, -218.0, 0.0, -0.02)
    if biome_id == 2:
        # Alpine Ridge: sweeping high pass with peaks and crags ahead
        return (0.0, -45.0, 0.14, 0.04)
    # Timber Outpost: snowy clearing looking toward the warm lantern-lit shelter framed by pines
    return (3.5, 22.0, math.pi - 0.15, 0.04)


def resolve_outpost_collision(pos: np.ndarray, biome_id: int, radius: float = 0.48) -> tuple[np.ndarray, bool]:
    """Keep the walker cleanly outside the three solid log walls of the Timber Outpost (open +Z front)."""
    if biome_id != 3:
        return pos, False
    p = pos.copy()
    x, z = float(p[0]), float(p[2])
    # Three solid wall segments + back bench + firewood stack (AABB in XZ)
    walls = (
        (-OUTPOST_HALF_W, OUTPOST_HALF_W, -OUTPOST_HALF_D - OUTPOST_WALL_T, -OUTPOST_HALF_D + OUTPOST_WALL_T),
        (-OUTPOST_HALF_W - OUTPOST_WALL_T, -OUTPOST_HALF_W + OUTPOST_WALL_T, -OUTPOST_HALF_D, OUTPOST_HALF_D),
        (OUTPOST_HALF_W - OUTPOST_WALL_T, OUTPOST_HALF_W + OUTPOST_WALL_T, -OUTPOST_HALF_D, OUTPOST_HALF_D),
        (-2.35, 1.15, -OUTPOST_HALF_D + 0.34, -OUTPOST_HALF_D + 1.02),  # back bench + brass radio
    )
    hit = False
    for x0, x1, z0, z1 in walls:
        cx = max(x0, min(x1, x))
        cz = max(z0, min(z1, z))
        dx, dz = x - cx, z - cz
        dist = math.hypot(dx, dz)
        if dist < radius:
            hit = True
            if dist > 1e-6:
                push = (radius - dist) / dist
                x += dx * push
                z += dz * push
            else:
                edges = [x - x0, x1 - x, z - z0, z1 - z]
                idx = int(np.argmin(edges))
                if idx == 0:
                    x = x0 - radius
                elif idx == 1:
                    x = x1 + radius
                elif idx == 2:
                    z = z0 - radius
                else:
                    z = z1 + radius
    # Gentle rounded collision around the glowing stone campfire hearth ring (0.0, 3.35)
    hdx, hdz = x - 0.0, z - 3.35
    hdist = math.hypot(hdx, hdz)
    hmin = 0.86 + radius
    if hdist < hmin:
        hit = True
        if hdist > 1e-5:
            push = (hmin - hdist) / hdist
            x += hdx * push
            z += hdz * push
        else:
            z += hmin
    if hit:
        p[0] = x
        p[2] = z
    return p, hit
