"""Procedural indexed meshes (terrain clipmap, glacial lake ice, winter trees,
boulders, trail cairns, Timber Outpost shelter) and fast CPU frustum culling."""
from __future__ import annotations
import math
import numpy as np
from biomes import (
    biome_macro_height,
    is_on_ice,
    outpost_base_y,
    red_tree_world_pos,
    LAKE_LEVEL,
    OUTPOST_HALF_W,
    OUTPOST_HALF_D,
    OUTPOST_WALL_T,
    OUTPOST_ROOF_H,
    LANTERN_POS_LOCAL,
)


def build_clipmap_mesh(half_cells: int = 28, rings: int = 9, base_cell: float = 0.35):
    """Watertight concentric clipmap grid covering ~2.6 km around camera.

    Each outer ring overlaps the inner ring by 2 cells (inner = M//2 - 2) with a
    subtle downward skirt on the overlapped inner collar so snapping never opens
    seams or cracks at any camera position.
    Vertex attributes (5f): local_x, local_z, cell_size, stitch_x, stitch_z.
    (stitch_x encodes skirt offset when negative.)
    """
    verts = []
    indices = []
    M = half_cells

    for r in range(rings):
        cell = base_cell * (2 ** r)
        inner = 0 if r == 0 else (M // 2 - 2)
        base_v = len(verts)
        stride = 2 * M + 1
        for iz in range(-M, M + 1):
            for ix in range(-M, M + 1):
                sx = 0.0
                sz = 0.0
                # Lower the overlapped inner collar slightly below inner ring to avoid Z-fighting
                if r > 0 and max(abs(ix), abs(iz)) <= inner + 1:
                    sx = -0.18 * cell
                verts.append((ix * cell, iz * cell, cell, sx, sz))

        for iz in range(-M, M):
            for ix in range(-M, M):
                if inner > 0 and (-inner <= ix < inner) and (-inner <= iz < inner):
                    continue
                i00 = base_v + (iz + M) * stride + (ix + M)
                i10 = i00 + 1
                i01 = i00 + stride
                i11 = i01 + 1
                if ((ix + iz) & 1) == 0:
                    indices.extend((i00, i01, i10, i10, i01, i11))
                else:
                    indices.extend((i00, i01, i11, i00, i11, i10))

    return np.asarray(verts, dtype='f4'), np.asarray(indices, dtype='u4')


def build_ice_mesh(radius: float = 290.0, segs: int = 72, rings: int = 28):
    """Radial flat mesh at LAKE_LEVEL for the Frozen Lake glacial ice sheet."""
    verts = [(0.0, LAKE_LEVEL, 0.0)]
    indices = []
    for ri in range(1, rings + 1):
        rr = radius * ((ri / rings) ** 1.35)
        for si in range(segs):
            a = si * math.tau / segs
            verts.append((math.cos(a) * rr, LAKE_LEVEL, math.sin(a) * rr))
    # Center fan
    for si in range(segs):
        snext = (si + 1) % segs
        indices.extend((0, 1 + snext, 1 + si))
    # Outer rings
    for ri in range(1, rings):
        r0 = 1 + (ri - 1) * segs
        r1 = 1 + ri * segs
        for si in range(segs):
            snext = (si + 1) % segs
            a0, b0 = r0 + si, r0 + snext
            a1, b1 = r1 + si, r1 + snext
            indices.extend((a0, b0, a1, b0, b1, a1))
    return np.asarray(verts, dtype='f4'), np.asarray(indices, dtype='u4')


def build_rain_cylinders_mesh(radii=(3.2, 7.5, 15.0, 28.0), segs: int = 36, y_bot: float = -10.0, y_top: float = 26.0):
    """4 concentric open-ended camera-centered rain cylinders for AAA wind-sheared rain sheets.
    Vertex attributes (6f): local_x, local_y, local_z, u_around, v_vert, layer_id.
    """
    verts = []
    indices = []
    v_rings = 6
    for li, rad in enumerate(radii):
        base = len(verts)
        stride = segs + 1
        for ri in range(v_rings + 1):
            vf = ri / v_rings
            yy = y_bot + vf * (y_top - y_bot)
            for si in range(segs + 1):
                uf = si / segs
                ang = uf * math.tau
                verts.append((math.cos(ang) * rad, yy, math.sin(ang) * rad, uf, vf, float(li)))
        for ri in range(v_rings):
            for si in range(segs):
                i00 = base + ri * stride + si
                i10 = i00 + 1
                i01 = i00 + stride
                i11 = i01 + 1
                indices.extend((i00, i01, i10, i10, i01, i11))
    return np.asarray(verts, dtype='f4'), np.asarray(indices, dtype='u4')


class _MeshBuilder:
    """Helper collecting indexed triangles with (pos3, norm3, snow1, sway1, mat1, col3)."""

    def __init__(self):
        self.v = []
        self.i = []

    def add_tri(self, p0, p1, p2, snow, sway, mat, col, n0=None, n1=None, n2=None):
        p0 = np.asarray(p0, dtype='f4')
        p1 = np.asarray(p1, dtype='f4')
        p2 = np.asarray(p2, dtype='f4')
        if n0 is None:
            fn = np.cross(p1 - p0, p2 - p0)
            ln = float(np.linalg.norm(fn))
            fn = fn / ln if ln > 1e-7 else np.array([0.0, 1.0, 0.0], dtype='f4')
            n0 = n1 = n2 = fn
        base = len(self.v)
        for p, n in ((p0, n0), (p1, n1), (p2, n2)):
            sw = float(sway(p)) if callable(sway) else float(sway)
            sn = float(snow(p, n)) if callable(snow) else float(snow)
            c = col(p, n) if callable(col) else col
            self.v.append((
                float(p[0]), float(p[1]), float(p[2]),
                float(n[0]), float(n[1]), float(n[2]),
                sn, sw, float(mat),
                float(c[0]), float(c[1]), float(c[2]),
            ))
        self.i.extend((base, base + 1, base + 2))

    def add_quad(self, p0, p1, p2, p3, snow, sway, mat, col):
        self.add_tri(p0, p1, p2, snow, sway, mat, col)
        self.add_tri(p0, p2, p3, snow, sway, mat, col)

    def add_box(self, center, half, snow, sway, mat, col):
        cx, cy, cz = center
        hx, hy, hz = half
        c000 = (cx - hx, cy - hy, cz - hz)
        c100 = (cx + hx, cy - hy, cz - hz)
        c110 = (cx + hx, cy + hy, cz - hz)
        c010 = (cx - hx, cy + hy, cz - hz)
        c001 = (cx - hx, cy - hy, cz + hz)
        c101 = (cx + hx, cy - hy, cz + hz)
        c111 = (cx + hx, cy + hy, cz + hz)
        c011 = (cx - hx, cy + hy, cz + hz)
        # Outward CCW faces
        self.add_quad(c001, c101, c111, c011, snow, sway, mat, col)  # +Z
        self.add_quad(c100, c000, c010, c110, snow, sway, mat, col)  # -Z
        self.add_quad(c101, c100, c110, c111, snow, sway, mat, col)  # +X
        self.add_quad(c000, c001, c011, c010, snow, sway, mat, col)  # -X
        self.add_quad(c011, c111, c110, c010, snow, sway, mat, col)  # +Y
        self.add_quad(c000, c100, c101, c001, snow, sway, mat, col)  # -Y

    def add_tapered_cylinder(self, y0, y1, r0, r1, segs, snow, sway, mat, col, cx=0.0, cz=0.0):
        for s in range(segs):
            a0 = s * math.tau / segs
            a1 = (s + 1) * math.tau / segs
            p00 = (cx + math.cos(a0) * r0, y0, cz + math.sin(a0) * r0)
            p10 = (cx + math.cos(a1) * r0, y0, cz + math.sin(a1) * r0)
            p11 = (cx + math.cos(a1) * r1, y1, cz + math.sin(a1) * r1)
            p01 = (cx + math.cos(a0) * r1, y1, cz + math.sin(a0) * r1)
            # Outward CCW winding (since +a goes CW viewed from +Y)
            self.add_quad(p00, p01, p11, p10, snow, sway, mat, col)

    def add_cone(self, p0, r0, p1, r1, segs, snow, sway, mat, col):
        a = np.asarray(p0, dtype='f4')
        b = np.asarray(p1, dtype='f4')
        axis = b - a
        nrm = float(np.linalg.norm(axis))
        if nrm < 1e-6:
            return
        d = axis / nrm
        ref = np.array([1.0, 0.0, 0.0], dtype='f4') if abs(float(d[1])) > 0.92 else np.array([0.0, 1.0, 0.0], dtype='f4')
        u = np.cross(d, ref)
        u /= float(np.linalg.norm(u))
        v = np.cross(d, u)
        for s in range(segs):
            t0 = s * math.tau / segs
            t1 = (s + 1) * math.tau / segs
            dir0 = u * math.cos(t0) + v * math.sin(t0)
            dir1 = u * math.cos(t1) + v * math.sin(t1)
            self.add_quad(a + dir0 * r0, a + dir1 * r0, b + dir1 * r1, b + dir0 * r1, snow, sway, mat, col)

    def finish(self):
        return np.asarray(self.v, dtype='f4'), np.asarray(self.i, dtype='u4')


def build_spruce_mesh(seed: int = 101):
    """Layered boreal spruce (~12 m nominal height) with drooping star-whorl boughs and snow pillows."""
    rng = np.random.default_rng(seed)
    mb = _MeshBuilder()
    height = 12.2
    bark = (0.14, 0.11, 0.09)
    needle_dark = (0.045, 0.095, 0.068)
    needle_mid = (0.062, 0.125, 0.085)

    def sway_fn(p):
        return max(0.0, (p[1] / height)) ** 1.6

    # Slightly sunk trunk root so trees stay grounded on slopes
    mb.add_tapered_cylinder(-0.8, height * 0.88, 0.34, 0.06, 7, 0.0, sway_fn, 1.0, bark)

    tiers = 8
    for ti in range(tiers):
        f = ti / (tiers - 1)
        y_base = 1.6 + f * (height - 2.6)
        y_top = y_base + (2.35 - f * 0.95)
        outer_r = (3.05 * (1.0 - f * 0.78)) * rng.uniform(0.92, 1.08)
        lobes = 7 if ti < 4 else (6 if ti < 6 else 5)
        rot = ti * 0.67 + rng.uniform(-0.2, 0.2)
        col = needle_dark if ti % 2 == 0 else needle_mid
        apex = (rng.uniform(-0.08, 0.08), y_top, rng.uniform(-0.08, 0.08))
        under = (0.0, y_base + 0.25, 0.0)

        ring_pts = []
        for s in range(lobes * 2):
            a = rot + s * math.pi / lobes
            is_tip = (s % 2) == 0
            rad = outer_r * (rng.uniform(0.92, 1.10) if is_tip else rng.uniform(0.52, 0.64))
            droop = -0.38 * (1.0 - f * 0.55) if is_tip else 0.12
            ring_pts.append((math.cos(a) * rad, y_base + droop, math.sin(a) * rad))

        for s in range(len(ring_pts)):
            p0 = ring_pts[s]
            p1 = ring_pts[(s + 1) % len(ring_pts)]
            # Upper bough face catches snow pillows on top while exposing deep dark evergreen tips
            mb.add_tri(apex, p1, p0, lambda p, n, ff=f: max(0.0, min(0.86, (n[1] - 0.28) * 1.15 + 0.14 * ff)), sway_fn, 0.0, col)
            # Dark shadowed evergreen underside of bough
            mb.add_tri(under, p0, p1, 0.0, sway_fn, 0.0, (col[0] * 0.55, col[1] * 0.58, col[2] * 0.62))

    # Narrow snowy spire tip
    mb.add_tapered_cylinder(height - 1.3, height + 0.45, 0.48, 0.02, 5, 0.72, sway_fn, 0.0, needle_mid)
    return mb.finish()


def build_pine_mesh(seed: int = 202):
    """Shaggy boreal pine (~11 m nominal height) with rich layered asymmetric evergreen boughs."""
    rng = np.random.default_rng(seed)
    mb = _MeshBuilder()
    height = 11.2
    bark_low = (0.16, 0.11, 0.085)
    bark_hi = (0.21, 0.14, 0.098)
    needles_a = (0.042, 0.098, 0.064)
    needles_b = (0.058, 0.120, 0.078)

    def sway_fn(p):
        return max(0.0, (p[1] / height)) ** 1.55

    lean_x, lean_z = 0.28, -0.20
    mb.add_tapered_cylinder(-0.8, height * 0.52, 0.34, 0.19, 7, 0.0, sway_fn, 1.0, bark_low)
    mb.add_tapered_cylinder(height * 0.50, height * 0.88, 0.19, 0.06, 6, 0.0, sway_fn, 1.0, bark_hi, lean_x * 0.6, lean_z * 0.6)

    # 6 fuller irregular drooping bough whorls (wider & shaggier than spruce, natural evergreen silhouettes)
    for ti in range(6):
        f = ti / 5.0
        y_base = 3.2 + f * (height - 4.2)
        cx = lean_x * (0.25 + 0.75 * f) + rng.uniform(-0.32, 0.32) * (1.0 - f * 0.5)
        cz = lean_z * (0.25 + 0.75 * f) + rng.uniform(-0.32, 0.32) * (1.0 - f * 0.5)
        outer_r = (3.35 * (1.0 - f * 0.68)) * rng.uniform(0.88, 1.14)
        lobes = 6 if ti < 3 else 5
        rot = ti * 0.92 + rng.uniform(-0.25, 0.25)
        col = needles_a if ti % 2 == 0 else needles_b
        apex = (cx, y_base + 2.1 - f * 0.65, cz)
        under = (cx, y_base + 0.18, cz)
        pts = []
        for s in range(lobes * 2):
            a = rot + s * math.pi / lobes
            is_tip = (s % 2) == 0
            rad = outer_r * (rng.uniform(0.86, 1.16) if is_tip else rng.uniform(0.55, 0.70))
            droop = rng.uniform(-0.42, -0.15) if is_tip else 0.14
            pts.append((cx + math.cos(a) * rad, y_base + droop, cz + math.sin(a) * rad))
        for s in range(len(pts)):
            p0 = pts[s]
            p1 = pts[(s + 1) % len(pts)]
            mb.add_tri(apex, p1, p0, lambda p, n, ff=f: max(0.0, min(0.82, (n[1] - 0.30) * 1.1 + 0.12 * ff)), sway_fn, 0.0, col)
            mb.add_tri(under, p0, p1, 0.0, sway_fn, 0.0, (col[0] * 0.52, col[1] * 0.55, col[2] * 0.58))
    return mb.finish()


def build_rock_mesh(seed: int = 303):
    """Angular faceted granite/basalt erratic boulder (~1.0 m nominal radius)."""
    rng = np.random.default_rng(seed)
    # Build icosahedron then subdivide once and displace radially with directional facets
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    raw_v = [
        (-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0),
        (0, -1, phi), (0, 1, phi), (0, -1, -phi), (0, 1, -phi),
        (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1),
    ]
    verts = [np.array(v, dtype='f4') / math.sqrt(1.0 + phi * phi) for v in raw_v]
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    # Subdivide once for craggy faceted granite silhouette
    mid_cache = {}

    def midpoint(a, b):
        key = (min(a, b), max(a, b))
        if key not in mid_cache:
            m = (verts[a] + verts[b]) * 0.5
            m /= np.linalg.norm(m)
            mid_cache[key] = len(verts)
            verts.append(m)
        return mid_cache[key]

    sub_faces = []
    for a, b, c in faces:
        ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
        sub_faces.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])

    # Deterministic craggy displacement + slightly flatter base
    displaced = []
    planes = rng.normal(size=(6, 3))
    planes /= np.linalg.norm(planes, axis=1, keepdims=True)
    for v in verts:
        r = 1.0
        for pl in planes:
            d = float(np.dot(v, pl))
            if d > 0.35:
                r -= (d - 0.35) * 0.34
        r = max(0.74, r) * rng.uniform(0.90, 1.10)
        p = v * r
        p[0] *= 1.25
        p[1] *= 0.78 if p[1] > 0 else 0.55
        p[2] *= 1.10
        p[1] += 0.22
        displaced.append(p)

    mb = _MeshBuilder()
    rock_col = (0.20, 0.21, 0.23)
    for a, b, c in sub_faces:
        mb.add_tri(
            displaced[a], displaced[b], displaced[c],
            lambda p, n: max(0.0, min(1.0, (n[1] - 0.38) * 2.1)),
            0.0, 2.0, rock_col,
        )
    return mb.finish()


def build_cairn_mesh():
    """Organic hand-stacked flat glacial stone alpine cairn (~1.45 m tall)."""
    mb = _MeshBuilder()
    stones = (
        (0.0, 0.0, 0.0, 0.68, 0.24, 0.58, (0.22, 0.23, 0.25)),
        (0.06, 0.24, -0.04, 0.54, 0.22, 0.48, (0.26, 0.27, 0.29)),
        (-0.05, 0.48, 0.03, 0.42, 0.19, 0.38, (0.20, 0.21, 0.23)),
        (0.03, 0.69, -0.02, 0.32, 0.17, 0.29, (0.25, 0.26, 0.28)),
        (-0.02, 0.88, 0.01, 0.22, 0.14, 0.21, (0.23, 0.24, 0.26)),
        (0.01, 1.04, 0.0, 0.14, 0.11, 0.13, (0.28, 0.28, 0.30)),
    )
    for cx, cy, cz, rx, ry, rz, col in stones:
        mb.add_box((cx, cy + ry * 0.5, cz), (rx, ry * 0.5, rz), lambda p, n: max(0.0, min(0.9, (n[1] - 0.45) * 2.0)), 0.0, 2.0, col)
    return mb.finish()


def build_outpost_mesh():
    """Walkable open-front Nordic Timber Outpost shelter with heavy snow roof and warm lantern.

    Built in local coordinates with floor resting on y=0. Matches collision boxes in biomes.py.
    """
    mb = _MeshBuilder()
    hw = OUTPOST_HALF_W
    hd = OUTPOST_HALF_D
    wt = OUTPOST_WALL_T
    wall_h = 3.15
    ridge_h = OUTPOST_ROOF_H

    timber_wall = (0.23, 0.15, 0.10)
    timber_dark = (0.15, 0.10, 0.07)
    deck_wood = (0.20, 0.14, 0.095)
    snow_roof = (0.94, 0.96, 1.00)
    iron = (0.08, 0.08, 0.09)
    lantern_glow = (1.0, 0.72, 0.30)

    # Solid timber foundation crib extending -1.4 m into snowbank so corners never float
    mb.add_box((0.0, -0.68, 0.90), (hw + 0.42, 0.72, hd + 1.24), 0.0, 0.0, 1.0, timber_dark)
    # Weathered slate flagstone interior & porch floor (matches stone cabin footsteps!)
    slate_a = (0.18, 0.19, 0.21)
    slate_b = (0.14, 0.15, 0.17)
    slate_c = (0.21, 0.22, 0.24)
    mb.add_box((0.0, 0.07, 0.95), (hw + 0.55, 0.15, hd + 1.35), 0.0, 0.0, 2.0, slate_b)
    # Individual recessed weathered flagstone slabs across the cabin floor
    for gx in range(-4, 5):
        for gz in range(-3, 5):
            sx = gx * 1.04
            sz = gz * 1.08 + 0.42
            col_s = (slate_a, slate_b, slate_c)[(gx * 3 + gz * 5) % 3]
            mb.add_box((sx, 0.225, sz), (0.48, 0.022, 0.50), 0.0, 0.0, 2.0, col_s)
    # Front stone threshold step
    mb.add_box((0.0, 0.00, hd + 2.55), (2.6, 0.17, 0.40), 0.25, 0.0, 2.0, slate_a)

    # Three solid overlapping stacked-log walls (zero pinholes or shadow gaps)
    courses = 8
    ch = wall_h / courses
    for k in range(courses):
        cy = 0.22 + (k + 0.5) * ch
        col = timber_wall if k % 2 == 0 else (timber_wall[0] * 0.86, timber_wall[1] * 0.86, timber_wall[2] * 0.86)
        # Back wall (-Z)
        mb.add_box((0.0, cy, -hd), (hw + 0.40, ch * 0.52, wt * 0.56), 0.0, 0.0, 1.0, col)
        # Left wall (-X)
        mb.add_box((-hw, cy, 0.0), (wt * 0.56, ch * 0.52, hd + 0.40), 0.0, 0.0, 1.0, col)
        # Right wall (+X)
        mb.add_box((hw, cy, 0.0), (wt * 0.56, ch * 0.52, hd + 0.40), 0.0, 0.0, 1.0, col)

    # Heavy corner posts supporting the overhanging front porch eaves
    for sx in (-1.0, 1.0):
        mb.add_box((sx * hw, 0.22 + wall_h * 0.5, hd + 1.85), (0.22, wall_h * 0.5, 0.22), 0.0, 0.0, 1.0, timber_dark)
    # Front header beam & interior ceiling cross-rafters
    mb.add_box((0.0, 0.22 + wall_h - 0.15, hd + 1.85), (hw + 0.35, 0.18, 0.18), 0.0, 0.0, 1.0, timber_dark)
    for rz in (-2.0, 0.0, 2.0, 3.6):
        mb.add_box((0.0, 0.22 + wall_h - 0.12, rz), (hw, 0.14, 0.12), 0.0, 0.0, 1.0, timber_dark)

    # Back gable fill triangle
    mb.add_tri(
        (-hw, 0.22 + wall_h, -hd), (hw, 0.22 + wall_h, -hd), (0.0, 0.22 + ridge_h, -hd),
        0.0, 0.0, 1.0, timber_dark,
    )
    mb.add_tri(
        (hw, 0.22 + wall_h, -hd + 0.02), (-hw, 0.22 + wall_h, -hd + 0.02), (0.0, 0.22 + ridge_h, -hd + 0.02),
        0.0, 0.0, 1.0, timber_dark,
    )

    # Pitched timber roof slabs + thick white snow blanket on top
    eave_w = hw + 1.15
    eave_z0 = -hd - 0.95
    eave_z1 = hd + 2.65
    eave_y = 0.22 + wall_h - 0.25
    top_y = 0.22 + ridge_h + 0.15
    for side in (-1.0, 1.0):
        # Underside timber roof plank
        p00 = (0.0, top_y, eave_z0)
        p01 = (0.0, top_y, eave_z1)
        p11 = (side * eave_w, eave_y, eave_z1)
        p10 = (side * eave_w, eave_y, eave_z0)
        if side > 0:
            mb.add_quad(p00, p01, p11, p10, 0.0, 0.0, 1.0, timber_dark)
        else:
            mb.add_quad(p10, p11, p01, p00, 0.0, 0.0, 1.0, timber_dark)
        # Thick snow blanket slab resting above the timber roof (+0.42 m thick)
        t = 0.42
        s00 = (0.0, top_y + t, eave_z0 - 0.08)
        s01 = (0.0, top_y + t, eave_z1 + 0.08)
        s11 = (side * (eave_w + 0.12), eave_y + t * 0.85, eave_z1 + 0.08)
        s10 = (side * (eave_w + 0.12), eave_y + t * 0.85, eave_z0 - 0.08)
        if side > 0:
            mb.add_quad(s00, s10, s11, s01, 1.0, 0.0, 3.0, snow_roof)
            # Front/back/outer snow thickness fascia
            mb.add_quad(p01, s01, s11, p11, 1.0, 0.0, 3.0, snow_roof)
            mb.add_quad(p10, s10, s00, p00, 1.0, 0.0, 3.0, snow_roof)
            mb.add_quad(p11, s11, s10, p10, 1.0, 0.0, 3.0, snow_roof)
        else:
            mb.add_quad(s01, s11, s10, s00, 1.0, 0.0, 3.0, snow_roof)
            mb.add_quad(p11, s11, s01, p01, 1.0, 0.0, 3.0, snow_roof)
            mb.add_quad(p00, s00, s10, p10, 1.0, 0.0, 3.0, snow_roof)
            mb.add_quad(p10, s10, s11, p11, 1.0, 0.0, 3.0, snow_roof)

    # Stacked firewood logs neatly tucked along the sheltered inner right wall
    for row in range(4):
        for col_i in range(4):
            lx = hw - 0.65
            ly = 0.36 + row * 0.24
            lz = -1.6 + col_i * 0.42
            mb.add_box((lx, ly, lz), (0.34, 0.11, 0.19), 0.0, 0.0, 1.0, (0.28, 0.19, 0.12))

    # Wooden bench along the sheltered back wall
    mb.add_box((-0.6, 0.68, -hd + 0.68), (1.75, 0.06, 0.32), 0.0, 0.0, 1.0, deck_wood)
    for bx in (-2.0, 0.8):
        mb.add_box((bx, 0.44, -hd + 0.68), (0.10, 0.22, 0.26), 0.0, 0.0, 1.0, timber_dark)

    # Weathered brass field radio sitting on the left end of the cabin bench
    rx, ry, rz = -1.65, 0.84, -hd + 0.68
    mb.add_box((rx, ry, rz), (0.20, 0.12, 0.13), 0.0, 0.0, 2.0, (0.20, 0.16, 0.11))
    mb.add_box((rx + 0.15, ry + 0.26, rz - 0.04), (0.012, 0.24, 0.012), 0.0, 0.0, 2.0, iron)
    # Faint warm amber tuning dial glowing on the radio faceplate
    mb.add_box((rx - 0.02, ry + 0.02, rz + 0.132), (0.075, 0.032, 0.006), 0.0, 0.0, 4.0, (1.0, 0.52, 0.16))

    # Stone-ringed glowing hearth / campfire ember pit near front porch opening
    hx, hy, hz = 0.0, 0.25, 3.35
    for k in range(10):
        a = k * math.tau / 10.0
        mb.add_box(
            (hx + math.cos(a) * 0.68, hy + 0.09, hz + math.sin(a) * 0.68),
            (0.16, 0.09, 0.14), 0.0, 0.0, 2.0, slate_a if k % 2 == 0 else slate_c,
        )
    # Glowing hot ember mound visible cleanly above the stone hearth ring (mat=4.0 emissive!)
    mb.add_box((hx, hy + 0.12, hz), (0.46, 0.08, 0.46), 0.0, 0.0, 4.0, (1.0, 0.34, 0.06))
    mb.add_box((hx, hy + 0.19, hz), (0.30, 0.07, 0.30), 0.0, 0.0, 4.0, (1.0, 0.62, 0.14))
    mb.add_box((hx + 0.05, hy + 0.24, hz - 0.03), (0.14, 0.04, 0.14), 0.0, 0.0, 4.0, (1.0, 0.82, 0.34))
    # Charred crossed split firewood logs resting over glowing ember bed
    mb.add_box((hx - 0.08, hy + 0.22, hz - 0.05), (0.42, 0.055, 0.065), 0.0, 0.0, 1.0, (0.09, 0.065, 0.055))
    mb.add_box((hx + 0.07, hy + 0.27, hz + 0.06), (0.065, 0.055, 0.40), 0.0, 0.0, 1.0, (0.10, 0.07, 0.055))

    # Hanging iron lantern + glowing amber glass core under front porch beam
    lx, ly, lz = float(LANTERN_POS_LOCAL[0]), float(LANTERN_POS_LOCAL[1]) + 0.22, float(LANTERN_POS_LOCAL[2])
    mb.add_box((lx, ly + 0.32, lz), (0.03, 0.22, 0.03), 0.0, 0.0, 2.0, iron)
    mb.add_box((lx, ly + 0.14, lz), (0.14, 0.03, 0.14), 0.0, 0.0, 2.0, iron)
    mb.add_box((lx, ly - 0.14, lz), (0.13, 0.03, 0.13), 0.0, 0.0, 2.0, iron)
    mb.add_box((lx, ly, lz), (0.10, 0.13, 0.10), 0.0, 0.0, 4.0, lantern_glow)

    return mb.finish()


def build_fallen_log_mesh(seed: int = 505):
    """Snow-blanketed fallen boreal pine trunk (~4.6 m long) with broken branch stubs."""
    mb = _MeshBuilder()
    bark = (0.16, 0.12, 0.09)
    moss = (0.14, 0.17, 0.11)
    segs = 7
    r0, r1 = 0.26, 0.17
    length = 4.6
    # Horizontal tapered cylinder lying along local X with slight bow
    for k in range(5):
        x0 = -length * 0.5 + k * (length / 5.0)
        x1 = x0 + (length / 5.0)
        ra = r0 + (r1 - r0) * (k / 5.0)
        rb = r0 + (r1 - r0) * ((k + 1) / 5.0)
        ya = 0.20 + math.sin(k * 0.7) * 0.03
        yb = 0.20 + math.sin((k + 1) * 0.7) * 0.03
        for s in range(segs):
            a0 = s * math.tau / segs
            a1 = (s + 1) * math.tau / segs
            p00 = (x0, ya + math.sin(a0) * ra, math.cos(a0) * ra)
            p01 = (x0, ya + math.sin(a1) * ra, math.cos(a1) * ra)
            p11 = (x1, yb + math.sin(a1) * rb, math.cos(a1) * rb)
            p10 = (x1, yb + math.sin(a0) * rb, math.cos(a0) * rb)
            col = bark if s % 2 == 0 else moss
            # Outward CCW winding around local +X trunk axis
            mb.add_quad(p00, p10, p11, p01, lambda p, n: max(0.0, min(1.0, (n[1] - 0.24) * 2.1)), 0.0, 1.0, col)
    # Organic tapered broken limb stubs jutting out from the fallen trunk
    mb.add_cone((-0.75, 0.26, 0.10), 0.09, (-0.52, 0.56, 0.44), 0.03, 5, 0.45, 0.0, 1.0, bark)
    mb.add_cone((1.05, 0.24, -0.08), 0.08, (1.28, 0.50, -0.38), 0.025, 5, 0.45, 0.0, 1.0, bark)
    return mb.finish()


def build_birch_snag_mesh(seed: int = 606):
    """Pale silver-barked leafless winter birch / deadwood snag (~7.8 m tall)."""
    rng = np.random.default_rng(seed)
    mb = _MeshBuilder()
    silver_a = (0.72, 0.74, 0.75)
    silver_b = (0.52, 0.53, 0.55)
    dark_knot = (0.18, 0.18, 0.19)
    # Slender slightly curved pale trunk
    cx, cz = 0.0, 0.0
    for k in range(8):
        y0 = k * 0.95
        y1 = (k + 1) * 0.95
        nx = cx + rng.uniform(-0.10, 0.10)
        nz = cz + rng.uniform(-0.10, 0.10)
        r0 = 0.17 * (1.0 - k * 0.095)
        r1 = 0.17 * (1.0 - (k + 1) * 0.095)
        sway = lambda p: max(0.0, (p[1] - 1.5) / 7.5)
        col = dark_knot if k in (1, 4) else (silver_a if k % 2 == 0 else silver_b)
        mb.add_cone((cx, y0, cz), r0, (nx, y1, nz), max(0.03, r1), 6, 0.12, sway, 1.0, col)
        # Forked bare winter branches starting above 3.2 m
        if k >= 3 and k <= 6:
            for side in (-1.0, 1.0):
                ang = rng.uniform(0.0, math.tau)
                blen = rng.uniform(1.1, 2.2) * (1.0 - (k - 3) * 0.15)
                bx = nx + math.cos(ang) * blen
                bz = nz + math.sin(ang) * blen
                by = y1 + rng.uniform(0.55, 1.15)
                mb.add_cone((nx, y1 - 0.1, nz), max(0.025, r1 * 0.65), (bx, by, bz), 0.014, 4, 0.35, sway, 1.0, silver_b)
        cx, cz = nx, nz
    return mb.finish()


def build_spire_rock_mesh(seed: int = 707):
    """Tall angular wind-carved alpine granite crag / cliff spire (~5.4 m tall)."""
    rng = np.random.default_rng(seed)
    mb = _MeshBuilder()
    col_a = (0.18, 0.19, 0.22)
    col_b = (0.23, 0.24, 0.27)
    # Asymmetric granite crag massif: primary peak + closely wedged lateral ridge shoulder (no detached tooth-hole illusion)
    pillars = (
        (0.0, -0.75, 0.0, 2.15, 0.42, 5.7, 0.24, -0.14, col_a),
        (-1.55, -0.80, 0.22, 1.48, 0.34, 3.8, -0.48, 0.12, col_b),
        (1.42, -0.80, -0.25, 1.38, 0.30, 3.1, 0.42, -0.14, col_a),
    )
    for ox, oy, oz, rb, rt, h, leanx, leanz, col in pillars:
        segs = 7
        rings = []
        for r_i, (yf, rad) in enumerate(((0.0, rb), (0.45, rb * 0.76), (0.82, rt * 1.65), (1.0, rt))):
            ring = []
            for s in range(segs):
                a = s * math.tau / segs + r_i * 0.14
                rr = rad * rng.uniform(0.88, 1.12)
                ring.append((ox + leanx * yf + math.cos(a) * rr, oy + h * yf, oz + leanz * yf + math.sin(a) * rr))
            rings.append(ring)
        for r_i in range(len(rings) - 1):
            for s in range(segs):
                s1 = (s + 1) % segs
                mb.add_quad(
                    rings[r_i][s], rings[r_i + 1][s], rings[r_i + 1][s1], rings[r_i][s1],
                    lambda p, n: max(0.0, min(0.82, (n[1] - 0.48) * 1.85)), 0.0, 2.0, col,
                )
        # Jagged granite summit cap with subtle frost/snow catch only on flattest crest
        apex = (ox + leanx, oy + h + 0.38, oz + leanz)
        for s in range(segs):
            mb.add_tri(
                rings[-1][s], apex, rings[-1][(s + 1) % segs],
                lambda p, n: max(0.0, min(0.68, (n[1] - 0.50) * 1.65)), 0.0, 2.0, col,
            )
    return mb.finish()


def build_dock_mesh():
    """Snow-dusted weathered timber shoreline dock extending onto Frozen Lake (~11 m long)."""
    mb = _MeshBuilder()
    wood_a = (0.20, 0.16, 0.12)
    wood_b = (0.16, 0.13, 0.10)
    piling = (0.12, 0.10, 0.08)
    # Heavy vertical timber pilings anchored deep into lake bed (-2.2 m)
    for px in (-1.25, 1.25):
        for pz in (-4.8, -1.6, 1.6, 4.8):
            mb.add_box((px, -0.75, pz), (0.12, 1.38, 0.12), 0.25, 0.0, 1.0, piling)
    # Longitudinal stringer beams
    for px in (-1.15, 0.0, 1.15):
        mb.add_box((px, 0.30, 0.0), (0.11, 0.10, 5.45), 0.0, 0.0, 1.0, piling)
    # Individual weathered deck planks with drifted snow clinging along edges
    for i in range(28):
        pz = -5.25 + i * 0.39
        col = wood_a if i % 2 == 0 else wood_b
        mb.add_box((0.0, 0.42, pz), (1.48, 0.04, 0.16), lambda p, n: 0.58 if abs(p[0]) > 0.95 else 0.18, 0.0, 1.0, col)
    # Mooring bollards at the lake-end corners
    for px in (-1.22, 1.22):
        mb.add_box((px, 0.72, 4.85), (0.11, 0.30, 0.11), 0.80, 0.0, 1.0, piling)
    return mb.finish()


def build_rowboat_mesh():
    """Upturned snow-drifted weathered wooden Nordic rowboat resting on the frozen shoreline."""
    mb = _MeshBuilder()
    hull_a = (0.22, 0.15, 0.10)
    hull_b = (0.17, 0.12, 0.08)
    keel = (0.13, 0.09, 0.07)
    # Faceted upturned hull stations along Z (-1.9 m to +1.9 m)
    stations = (
        (-1.90, 0.06, 0.18),
        (-1.25, 0.54, 0.56),
        (-0.35, 0.76, 0.66),
        (0.55,  0.74, 0.64),
        (1.35,  0.48, 0.50),
        (1.90,  0.05, 0.16),
    )
    for k in range(len(stations) - 1):
        z0, w0, h0 = stations[k]
        z1, w1, h1 = stations[k + 1]
        col = hull_a if k % 2 == 0 else hull_b
        for side in (-1.0, 1.0):
            # Lower gunwale to mid-hull
            p00 = (side * w0, 0.04, z0)
            p01 = (side * w0 * 0.72, h0 * 0.72, z0)
            p11 = (side * w1 * 0.72, h1 * 0.72, z1)
            p10 = (side * w1, 0.04, z1)
            # Mid-hull to upturned keel ridge
            q00 = p01
            q01 = (0.0, h0, z0)
            q11 = (0.0, h1, z1)
            q10 = p11
            if side > 0:
                mb.add_quad(p00, p01, p11, p10, lambda p, n: max(0.0, (n[1] - 0.35) * 1.6), 0.0, 1.0, col)
                mb.add_quad(q00, q01, q11, q10, lambda p, n: max(0.0, (n[1] - 0.22) * 1.9), 0.0, 1.0, col)
            else:
                mb.add_quad(p01, p00, p10, p11, lambda p, n: max(0.0, (n[1] - 0.35) * 1.6), 0.0, 1.0, col)
                mb.add_quad(q01, q00, q10, q11, lambda p, n: max(0.0, (n[1] - 0.22) * 1.9), 0.0, 1.0, col)
    # Raised keel ridge beam along the top of the upturned hull
    mb.add_box((0.0, 0.68, 0.05), (0.05, 0.06, 1.55), 0.90, 0.0, 1.0, keel)
    return mb.finish()


def build_trail_post_mesh():
    """Weathered Nordic winter trail marker stake with diagonal X-cross."""
    mb = _MeshBuilder()
    wood = (0.21, 0.16, 0.12)
    red_fade = (0.38, 0.14, 0.12)  # classic faded Nordic crimson winter trail cross
    mb.add_box((0.0, 1.15, 0.0), (0.06, 1.25, 0.06), 0.35, 0.0, 1.0, wood)
    # Cross-bars near top
    for ang in (0.65, -0.65):
        c, s = math.cos(ang), math.sin(ang)
        hl = 0.42
        hw = 0.045
        p0 = (-c * hl, 1.98 - s * hl, 0.07)
        p1 = (c * hl, 1.98 + s * hl, 0.07)
        # Build outward-facing front (+Z) and back (-Z) faces of the cross bar
        mb.add_quad(
            (p0[0] + s * hw, p0[1] - c * hw, 0.08),
            (p1[0] + s * hw, p1[1] - c * hw, 0.08),
            (p1[0] - s * hw, p1[1] + c * hw, 0.08),
            (p0[0] - s * hw, p0[1] + c * hw, 0.08),
            0.25, 0.0, 1.0, red_fade,
        )
        mb.add_quad(
            (p0[0] - s * hw, p0[1] + c * hw, -0.08),
            (p1[0] - s * hw, p1[1] + c * hw, -0.08),
            (p1[0] + s * hw, p1[1] - c * hw, -0.08),
            (p0[0] + s * hw, p0[1] - c * hw, -0.08),
            0.25, 0.0, 1.0, red_fade,
        )
    return mb.finish()


def build_figure_mesh():
    """Tall, still, narrow dark winter-coated peripheral silhouette (~2.05 m tall)."""
    mb = _MeshBuilder()
    coat = (0.045, 0.050, 0.058)
    # Tapered long winter greatcoat skirt & torso
    mb.add_cone((0.0, 0.0, 0.0), 0.30, (0.0, 1.48, 0.0), 0.21, 7, 0.0, 0.0, 1.0, coat)
    # Narrow shoulders
    mb.add_box((0.0, 1.54, 0.0), (0.27, 0.11, 0.14), 0.0, 0.0, 1.0, coat)
    # Bowed hooded head
    mb.add_cone((0.0, 1.65, 0.02), 0.14, (0.0, 2.04, 0.05), 0.05, 6, 0.0, 0.0, 1.0, coat)
    return mb.finish()


def build_red_tree_mesh(seed: int = 909):
    """Uncanny tall multi-shade crimson/oxblood/garnet winter spruce (~11.6 m tall, zero snow clinging, mat=5.0)."""
    rng = np.random.default_rng(seed)
    mb = _MeshBuilder()
    height = 11.6

    # Multi-tone charred mahogany/ironwood bark (dark root crevices -> weathered blood-stained trunk)
    def bark_col(p, n):
        hf = max(0.0, min(1.0, float(p[1]) / height))
        ang_var = 0.5 + 0.5 * math.sin(math.atan2(float(p[2]), float(p[0]) + 1e-5) * 3.0 + float(p[1]) * 1.4)
        return (
            0.036 + 0.052 * hf + 0.016 * ang_var,
            0.012 + 0.018 * hf + 0.005 * ang_var,
            0.015 + 0.019 * hf + 0.006 * ang_var,
        )

    # Rich multi-stop red palette (matching organic conifer depth instead of one flat red!):
    #   oxblood/black-cherry cores & lower brooding boughs -> deep wine-garnet mid-tiers -> vivid blood-crimson outer tips
    pal_oxblood = np.array((0.105, 0.008, 0.015), dtype=float)
    pal_wine    = np.array((0.235, 0.014, 0.025), dtype=float)
    pal_garnet  = np.array((0.385, 0.022, 0.032), dtype=float)
    pal_crimson = np.array((0.585, 0.038, 0.044), dtype=float)

    def sway_fn(p):
        return max(0.0, (p[1] / height)) ** 1.65

    mb.add_tapered_cylinder(-0.8, height * 0.88, 0.35, 0.06, 7, 0.0, sway_fn, 1.0, bark_col)
    tiers = 8
    for ti in range(tiers):
        f = ti / (tiers - 1)
        y_base = 1.5 + f * (height - 2.5)
        y_top = y_base + (2.30 - f * 0.90)
        outer_r = (3.15 * (1.0 - f * 0.76)) * rng.uniform(0.92, 1.08)
        lobes = 7 if ti < 4 else (6 if ti < 6 else 5)
        rot = ti * 0.71 + rng.uniform(-0.2, 0.2)
        apex = (rng.uniform(-0.10, 0.10), y_top, rng.uniform(-0.10, 0.10))
        under = (0.0, y_base + 0.22, 0.0)

        # Tier base palette shifts organically from dark brooding oxblood/wine below to richer garnet/crimson above
        tier_base = pal_wine * (1.0 - f * 0.55) + pal_garnet * (0.45 + f * 0.55)
        ring_pts = []
        ring_shades = []
        for s in range(lobes * 2):
            a = rot + s * math.pi / lobes
            is_tip = (s % 2) == 0
            rad = outer_r * (rng.uniform(0.92, 1.12) if is_tip else rng.uniform(0.50, 0.62))
            droop = -0.44 * (1.0 - f * 0.50) if is_tip else 0.10
            ring_pts.append((math.cos(a) * rad, y_base + droop, math.sin(a) * rad))
            # Per-lobe rich shade variation: deep oxblood recesses between lobes, garnet/crimson outer needle tips!
            if is_tip:
                t_tip = rng.uniform(0.18, 0.96) * (0.58 + 0.42 * f)
                sh = tier_base * (1.0 - t_tip) + pal_crimson * t_tip
                # Occasional brooding dark-wine bough tips for natural multi-shade contrast
                if rng.random() < 0.28:
                    sh = sh * 0.58 + pal_oxblood * 0.42
            else:
                # Deep inner lobe cleft stays dark dried-blood oxblood
                t_in = rng.uniform(0.55, 0.92)
                sh = pal_oxblood * t_in + pal_wine * (1.0 - t_in)
            ring_shades.append(sh)

        core_col = pal_oxblood * (0.72 - 0.22 * f) + pal_wine * (0.28 + 0.22 * f)
        under_core = pal_oxblood * 0.48
        for s in range(len(ring_pts)):
            p0 = ring_pts[s]
            p1 = ring_pts[(s + 1) % len(ring_pts)]
            c0 = ring_shades[s]
            c1 = ring_shades[(s + 1) % len(ring_shades)]

            def _top_col(p, n, _apex=apex, _p0=p0, _p1=p1, _core=core_col, _c0=c0, _c1=c1):
                if abs(float(p[0]) - _apex[0]) < 1e-4 and abs(float(p[1]) - _apex[1]) < 1e-4 and abs(float(p[2]) - _apex[2]) < 1e-4:
                    return _core
                if abs(float(p[0]) - _p0[0]) < 1e-4 and abs(float(p[2]) - _p0[2]) < 1e-4:
                    return _c0
                return _c1

            def _bot_col(p, n, _under=under, _p0=p0, _uc=under_core, _c0=c0, _c1=c1):
                if abs(float(p[0]) - _under[0]) < 1e-4 and abs(float(p[1]) - _under[1]) < 1e-4 and abs(float(p[2]) - _under[2]) < 1e-4:
                    return _uc
                if abs(float(p[0]) - _p0[0]) < 1e-4 and abs(float(p[2]) - _p0[2]) < 1e-4:
                    return _c0 * 0.42
                return _c1 * 0.42

            mb.add_tri(apex, p1, p0, 0.0, sway_fn, 5.0, _top_col)
            mb.add_tri(under, p0, p1, 0.0, sway_fn, 5.0, _bot_col)

    def crown_col(p, n):
        u = max(0.0, min(1.0, (float(p[1]) - (height - 1.3)) / 1.8))
        return pal_wine * (1.0 - u) + pal_crimson * u

    mb.add_tapered_cylinder(height - 1.3, height + 0.50, 0.44, 0.02, 5, 0.0, sway_fn, 5.0, crown_col)
    return mb.finish()


def build_monolith_mesh():
    """Haunted towering brutalist concrete monolith (~38 m tall, echoing Archive/monuments-v8)."""
    mb = _MeshBuilder()
    concrete = (0.14, 0.15, 0.17)
    dark_slit = (0.04, 0.045, 0.055)
    # Monolithic tapering brutalist slab with deep recessed vertical central cleft
    mb.add_box((-2.8, 18.0, 0.0), (1.75, 19.5, 2.4), 0.15, 0.0, 2.0, concrete)
    mb.add_box((2.8, 18.0, 0.0), (1.75, 19.5, 2.4), 0.15, 0.0, 2.0, concrete)
    # Top lintel bridge & deep recessed dark vertical core
    mb.add_box((0.0, 34.5, 0.0), (2.4, 3.0, 2.2), 0.40, 0.0, 2.0, concrete)
    mb.add_box((0.0, 16.0, 0.0), (1.1, 16.5, 1.4), 0.0, 0.0, 2.0, dark_slit)
    return mb.finish()


class BiomeScatter:
    """Deterministic per-biome instanced scenery with fast CPU frustum/distance culling."""

    def __init__(self):
        self.data: dict[int, dict[str, np.ndarray]] = {}
        self._build_all()

    def _pack(self, xs, ys, zs, scales, rots, tilts_x, tilts_z, tints):
        if len(xs) == 0:
            return np.zeros((0, 8), dtype='f4')
        return np.column_stack([xs, ys, zs, scales, rots, tilts_x, tilts_z, tints]).astype('f4')

    def _build_all(self):
        # Biome 0: Boreal Taiga — rich clustered spruce & pine woods with open walkable glades
        self.data[0] = self._scatter_taiga()
        # Biome 1: Frozen Lake — open black ice center ringed by shoreline pines & erratic boulders
        self.data[1] = self._scatter_lake()
        # Biome 2: Alpine Ridge — dramatic cliff boulders, trail cairns & gnarled krummholz pines
        self.data[2] = self._scatter_alpine()
        # Biome 3: Timber Outpost — cabin at (0,0), clearing around it, dense sheltering woods beyond
        self.data[3] = self._scatter_outpost()

    def _empty(self):
        return np.zeros((0, 8), dtype='f4')

    def _pack_dict(self, **lists):
        keys = ('spruce', 'pine', 'birch', 'rock', 'crag', 'fallen_log', 'dock', 'rowboat', 'outpost', 'red_tree')
        out = {}
        for k in keys:
            v = lists.get(k)
            if v is None or len(v) == 0:
                out[k] = self._empty()
            else:
                out[k] = np.asarray(v, dtype='f4').reshape(-1, 8)
        return out

    def _scatter_taiga(self):
        rng = np.random.default_rng(1007)
        spruce, pine, birch, rock, fallen_log = [], [], [], [], []
        rt = red_tree_world_pos(0)
        # Rich, multi-tier boreal forest over 520 m radius with dense groves & natural walkable glades
        n = 6800
        ang = rng.uniform(0.0, math.tau, n)
        rad = np.sqrt(rng.uniform(0.0, 1.0, n)) * 500.0
        xs = np.cos(ang) * rad
        zs = np.sin(ang) * rad
        density = 0.56 + 0.34 * np.sin(xs * 0.025 + 0.5) * np.cos(zs * 0.023 - 0.4) + 0.24 * np.sin((xs - zs) * 0.016)
        d_spawn = np.hypot(xs - 0.0, zs + 18.0)
        d_vista = np.hypot(xs - 4.0, zs - 12.0)
        d_red = np.hypot(xs - float(rt[0]), zs - float(rt[2]))
        keep = (d_spawn > 8.5) & (d_vista > 11.5) & (d_red > 6.5) & (rng.random(n) < np.clip(density * 0.78, 0.12, 0.90))
        xs, zs = xs[keep], zs[keep]
        ys = biome_macro_height(xs, zs, 0) - 0.15
        kinds = rng.random(len(xs))
        for x, y, z, k in zip(xs, ys, zs, kinds):
            rot = rng.uniform(0.0, math.tau)
            tx, tz = rng.uniform(-0.048, 0.048), rng.uniform(-0.048, 0.048)
            tint = rng.random()
            if k < 0.55:
                sc = rng.uniform(0.45, 0.72) if rng.random() < 0.28 else rng.uniform(0.76, 1.72)
                spruce.append((x, y, z, sc, rot, tx, tz, tint))
            elif k < 0.76:
                pine.append((x, y, z, rng.uniform(0.70, 1.50), rot, tx, tz, tint))
            elif k < 0.85:
                birch.append((x, y - 0.10, z, rng.uniform(0.78, 1.35), rot, tx * 1.3, tz * 1.3, tint))
            elif k < 0.94:
                rock.append((x, y - 0.25, z, rng.uniform(0.75, 3.4), rot, tx * 2, tz * 2, tint))
            else:
                fallen_log.append((x, y - 0.05, z, rng.uniform(0.75, 1.35), rot, rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04), tint))
        for lx, lz, lrot in ((-6.8, -6.5, 0.55), (12.5, 1.5, -0.85), (-11.0, 14.0, 1.25)):
            ly = biome_macro_height(lx, lz, 0) - 0.08
            fallen_log.append((lx, ly, lz, 1.05, lrot, 0.0, 0.0, 0.45))
        red_tree = [(float(rt[0]), float(rt[1]), float(rt[2]), 1.15, 0.4, 0.02, -0.02, 0.5)]
        return self._pack_dict(spruce=spruce, pine=pine, birch=birch, rock=rock, fallen_log=fallen_log, red_tree=red_tree)

    def _scatter_lake(self):
        rng = np.random.default_rng(2009)
        spruce, pine, birch, rock, fallen_log = [], [], [], [], []
        rt = red_tree_world_pos(1)
        n = 5200
        ang = rng.uniform(0.0, math.tau, n)
        rad = np.sqrt(rng.uniform(0.18, 1.0, n)) * 550.0
        xs = np.cos(ang) * rad
        zs = np.sin(ang) * rad
        ys = biome_macro_height(xs, zs, 1)
        d_spawn = np.hypot(xs - 0.0, zs + 218.0)
        d_dock = np.hypot(xs - 11.0, zs + 211.0)
        d_boat = np.hypot(xs + 12.5, zs + 214.5)
        d_red = np.hypot(xs - float(rt[0]), zs - float(rt[2]))
        keep = (ys > LAKE_LEVEL + 0.50) & (d_spawn > 9.5) & (d_dock > 7.0) & (d_boat > 5.0) & (d_red > 6.5)
        xs, ys, zs = xs[keep], ys[keep], zs[keep]
        kinds = rng.random(len(xs))
        for x, y, z, k in zip(xs, ys, zs, kinds):
            rot = rng.uniform(0.0, math.tau)
            tx, tz = rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04)
            tint = rng.random()
            near_shore = y < LAKE_LEVEL + 3.4
            if near_shore and k > 0.54:
                if k > 0.86:
                    fallen_log.append((x, y - 0.12, z, rng.uniform(0.75, 1.25), rot, 0.0, 0.0, tint))
                else:
                    rock.append((x, y - 0.30, z, rng.uniform(0.95, 4.2), rot, tx, tz, tint))
            elif k < 0.54:
                spruce.append((x, y - 0.20, z, rng.uniform(0.62, 1.56), rot, tx, tz, tint))
            elif k < 0.77:
                pine.append((x, y - 0.20, z, rng.uniform(0.72, 1.40), rot, tx, tz, tint))
            elif k < 0.87:
                birch.append((x, y - 0.15, z, rng.uniform(0.75, 1.28), rot, tx, tz, tint))
            else:
                rock.append((x, y - 0.35, z, rng.uniform(1.1, 4.6), rot, tx, tz, tint))
        dock = [(11.0, LAKE_LEVEL, -210.7, 1.0, 0.0, 0.0, 0.0, 0.5)]
        boat_z = -215.5
        boat_y = biome_macro_height(-11.8, boat_z, 1)
        while boat_y < LAKE_LEVEL + 0.35:
            boat_z -= 1.8
            boat_y = biome_macro_height(-11.8, boat_z, 1)
        rowboat = [(-11.8, boat_y - 0.08, boat_z, 1.05, 0.62, 0.04, -0.05, 0.5)]
        red_tree = [(float(rt[0]), float(rt[1]), float(rt[2]), 1.12, 1.1, -0.02, 0.03, 0.5)]
        return self._pack_dict(
            spruce=spruce, pine=pine, birch=birch, rock=rock, fallen_log=fallen_log,
            dock=dock, rowboat=rowboat, red_tree=red_tree,
        )

    def _scatter_alpine(self):
        rng = np.random.default_rng(3011)
        spruce, pine, birch, rock, crag = [], [], [], [], []
        rt = red_tree_world_pos(2)
        n = 3000
        ang = rng.uniform(0.0, math.tau, n)
        rad = np.sqrt(rng.uniform(0.0, 1.0, n)) * 510.0
        xs = np.cos(ang) * rad
        zs = np.sin(ang) * rad
        d_spawn = np.hypot(xs - 0.0, zs + 45.0)
        d_red = np.hypot(xs - float(rt[0]), zs - float(rt[2]))
        keep = (d_spawn > 9.5) & (d_red > 7.5)
        xs, zs = xs[keep], zs[keep]
        ys = biome_macro_height(xs, zs, 2)
        kinds = rng.random(len(xs))
        for x, y, z, k in zip(xs, ys, zs, kinds):
            rot = rng.uniform(0.0, math.tau)
            tint = rng.random()
            spine_x = math.sin(z * 0.0055) * 65.0
            off_trail = abs(x - spine_x)
            if off_trail > 12.0 and (k < 0.28 or (y > 14.0 and k < 0.42)):
                crag.append((x, y - 0.75, z, rng.uniform(0.85, 2.35), rot, rng.uniform(-0.10, 0.10), rng.uniform(-0.10, 0.10), tint))
            elif k < 0.66 or y > 18.0:
                if rng.random() < 0.65:
                    rock.append((x, y - 0.50, z, rng.uniform(1.1, 6.2), rot, rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), tint))
            elif k < 0.86:
                pine.append((x, y - 0.22, z, rng.uniform(0.32, 0.72), rot, rng.uniform(-0.16, 0.16), rng.uniform(-0.16, 0.16), tint))
            elif k < 0.94:
                spruce.append((x, y - 0.22, z, rng.uniform(0.35, 0.68), rot, rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12), tint))
            else:
                birch.append((x, y - 0.18, z, rng.uniform(0.38, 0.68), rot, rng.uniform(-0.18, 0.18), rng.uniform(-0.14, 0.14), tint))
        red_tree = [(float(rt[0]), float(rt[1]), float(rt[2]), 1.02, -0.5, 0.03, 0.02, 0.5)]
        return self._pack_dict(spruce=spruce, pine=pine, birch=birch, rock=rock, crag=crag, red_tree=red_tree)

    def _scatter_outpost(self):
        rng = np.random.default_rng(4013)
        spruce, pine, birch, rock, fallen_log = [], [], [], [], []
        rt = red_tree_world_pos(3)
        n = 4800
        ang = rng.uniform(0.0, math.tau, n)
        rad = np.sqrt(rng.uniform(0.0, 1.0, n)) * 480.0
        xs = np.cos(ang) * rad
        zs = np.sin(ang) * rad
        d_cabin = np.hypot(xs, zs - 2.0)
        d_path = np.hypot(xs - 2.0, zs - 16.0)
        d_red = np.hypot(xs - float(rt[0]), zs - float(rt[2]))
        density = 0.58 + 0.28 * np.sin(xs * 0.024) * np.cos(zs * 0.022)
        keep = (d_cabin > 14.5) & (d_path > 9.0) & (d_red > 6.5) & (rng.random(n) < np.clip(density, 0.28, 0.85))
        xs, zs = xs[keep], zs[keep]
        ys = biome_macro_height(xs, zs, 3) - 0.15
        kinds = rng.random(len(xs))
        for x, y, z, k in zip(xs, ys, zs, kinds):
            rot = rng.uniform(0.0, math.tau)
            tx, tz = rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04)
            tint = rng.random()
            if k < 0.56:
                sc = rng.uniform(0.50, 0.78) if rng.random() < 0.25 else rng.uniform(0.80, 1.65)
                spruce.append((x, y, z, sc, rot, tx, tz, tint))
            elif k < 0.78:
                pine.append((x, y, z, rng.uniform(0.76, 1.45), rot, tx, tz, tint))
            elif k < 0.87:
                birch.append((x, y - 0.10, z, rng.uniform(0.75, 1.32), rot, tx * 1.2, tz * 1.2, tint))
            elif k < 0.94:
                rock.append((x, y - 0.28, z, rng.uniform(0.85, 3.3), rot, tx, tz, tint))
            else:
                fallen_log.append((x, y - 0.06, z, rng.uniform(0.75, 1.25), rot, 0.0, 0.0, tint))
        ly = biome_macro_height(9.5, 11.5, 3) - 0.08
        fallen_log.append((9.5, ly, 11.5, 1.0, 0.95, 0.0, 0.0, 0.5))
        base = outpost_base_y()
        outpost = [(0.0, base, 0.0, 1.0, 0.0, 0.0, 0.0, 0.5)]
        red_tree = [(float(rt[0]), float(rt[1]), float(rt[2]), 1.12, 0.85, -0.02, -0.02, 0.5)]
        return self._pack_dict(
            spruce=spruce, pine=pine, birch=birch, rock=rock, fallen_log=fallen_log,
            outpost=outpost, red_tree=red_tree,
        )

    def visible(self, biome_id: int, cam_pos: np.ndarray, forward: np.ndarray, max_dist: float = 380.0, shadow: bool = False):
        """Fast vectorized CPU frustum + distance culling for all prop archetypes."""
        out = {}
        cx, cz = float(cam_pos[0]), float(cam_pos[2])
        fx, fz = float(forward[0]), float(forward[2])
        fn = math.hypot(fx, fz)
        if fn > 1e-5:
            fx /= fn
            fz /= fn
        small_props = {'fallen_log'}
        always_keep = {'outpost', 'dock', 'rowboat', 'red_tree'}
        for name, arr in self.data[biome_id].items():
            if len(arr) == 0:
                out[name] = arr
                continue
            if name in always_keep:
                out[name] = arr
                continue
            dx = arr[:, 0] - cx
            dz = arr[:, 2] - cz
            dist2 = dx * dx + dz * dz
            if shadow:
                limit = 88.0 if name in small_props else 132.0
            else:
                limit = 195.0 if name in small_props else (280.0 if name == 'rock' else max_dist)
            mask = dist2 <= limit * limit
            if not shadow:
                dot = dx * fx + dz * fz
                mask &= (dist2 < 484.0) | (dot > -16.0)
            out[name] = arr[mask]
        return out

    def canopy_and_collide(self, biome_id: int, pos: np.ndarray, radius: float = 0.45, jump_y: float = 0.0):
        """Compute local tree canopy shelter (0..1) and gently deflect walker around trunks/boulders/crags/rowboat."""
        p = pos.copy()
        x, z = float(p[0]), float(p[2])
        canopy = 0.0
        hit = False
        b = self.data[biome_id]
        colliders = [
            ('spruce', 0.42, 4.2),
            ('pine', 0.42, 4.2),
            ('red_tree', 0.44, 3.8),
            ('birch', 0.28, 1.6),
            ('rock', 0.95, 0.0),
            ('crag', 1.75, 0.0),
            ('rowboat', 1.15, 0.0),
        ]
        # Low fallen logs deflect grounded walkers, but you can cleanly hop over them with Space!
        if jump_y < 0.42:
            colliders.append(('fallen_log', 0.58, 0.0))
        for name, trunk_r, canopy_r in colliders:
            arr = b[name]
            if len(arr) == 0:
                continue
            dx = x - arr[:, 0]
            dz = z - arr[:, 2]
            dist2 = dx * dx + dz * dz
            near = np.flatnonzero(dist2 < 64.0)
            for idx in near:
                s = float(arr[idx, 3])
                d = math.sqrt(float(dist2[idx]))
                if canopy_r > 0.0 and d < canopy_r * s:
                    canopy = max(canopy, 1.0 - d / (canopy_r * s))
                min_d = trunk_r * s + radius
                if d < min_d:
                    hit = True
                    if d > 1e-5:
                        push = (min_d - d) / d
                        x += float(dx[idx]) * push
                        z += float(dz[idx]) * push
                    else:
                        x += min_d
        if hit:
            p[0] = x
            p[2] = z
        return p, canopy, hit

    def nearest_trees(self, biome_id: int, pos: np.ndarray, k: int = 2, max_dist: float = 45.0):
        """Return up to k nearest spruce/pine crown positions (x, y, z) for 3D HRTF forest audio."""
        b = self.data[biome_id]
        parts = [b[n] for n in ('spruce', 'pine') if len(b[n]) > 0]
        if not parts:
            return []
        arr = np.vstack(parts)
        dx = arr[:, 0] - float(pos[0])
        dz = arr[:, 2] - float(pos[2])
        d2 = dx * dx + dz * dz
        valid = np.flatnonzero(d2 < max_dist * max_dist)
        if len(valid) == 0:
            return []
        order = valid[np.argsort(d2[valid])[:k]]
        out = []
        for idx in order:
            s = float(arr[idx, 3])
            out.append((float(arr[idx, 0]), float(arr[idx, 1]) + 4.8 * s, float(arr[idx, 2]), math.sqrt(float(d2[idx]))))
        return out
