"""Parse binary FBX 7700 Mixamo-rigged PSX characters into full 15-bone GPU-skinned .npz + 256x256 PNGs.

Improvements over the old 4-weight hack:
  - Preserves 100% untouched FBX bind geometry (ZERO destructive arm-drop folding into the torso!)
  - Maps all Mixamo deformer weights cleanly onto a canonical 15-bone hierarchy:
      0: Hips, 1: Spine, 2: Chest, 3: Neck, 4: Head,
      5: LeftUpperArm, 6: LeftForeArm, 7: RightUpperArm, 8: RightForeArm,
      9: LeftThigh, 10: LeftShin, 11: LeftFoot,
     12: RightThigh, 13: RightShin, 14: RightFoot
  - Extracts exact bind-pose world joint pivots from FBX TransformLink matrices
  - Computes each character's exact rest upper-arm abduction angle so the runtime solver
    hangs arms naturally beside the body with guaranteed lateral clearance
  - For first-person player_goth: trims ONLY Head & upper Neck so shoulders, arms, torso,
    legs, and boots remain 100% intact when looking down!
"""
from __future__ import annotations
import math
import re
import shutil
import struct
import subprocess
import tempfile
import zipfile
import zlib
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
PROJECT = ROOT.parent
ARCHIVE_DIR = PROJECT / 'Archive' / 'characters'
OUT_DIR = ROOT / 'assets' / 'chars'

BONE_NAMES = (
    'Hips',           # 0
    'Spine',          # 1
    'Chest',          # 2
    'Neck',           # 3
    'Head',           # 4
    'LeftUpperArm',   # 5
    'LeftForeArm',    # 6
    'RightUpperArm',  # 7
    'RightForeArm',   # 8
    'LeftThigh',      # 9
    'LeftShin',       # 10
    'LeftFoot',       # 11
    'RightThigh',     # 12
    'RightShin',      # 13
    'RightFoot',      # 14
)

BONE_PARENTS = np.array([
    -1,  # 0 Hips
    0,   # 1 Spine
    1,   # 2 Chest
    2,   # 3 Neck
    3,   # 4 Head
    2,   # 5 LeftUpperArm
    5,   # 6 LeftForeArm
    2,   # 7 RightUpperArm
    7,   # 8 RightForeArm
    0,   # 9 LeftThigh
    9,   # 10 LeftShin
    10,  # 11 LeftFoot
    0,   # 12 RightThigh
    12,  # 13 RightShin
    13,  # 14 RightFoot
], dtype=np.int32)

# Primary Mixamo bone name whose TransformLink provides each canonical joint pivot
PIVOT_BONE_KEYS = {
    0: 'hips',
    1: 'spine',
    2: 'spine2',
    3: 'neck',
    4: 'head',
    5: 'leftarm',
    6: 'leftforearm',
    7: 'rightarm',
    8: 'rightforearm',
    9: 'leftupleg',
    10: 'leftleg',
    11: 'leftfoot',
    12: 'rightupleg',
    13: 'rightleg',
    14: 'rightfoot',
}


def map_mixamo_bone(raw_name: str) -> int:
    """Map any mixamorig:* bone name into canonical 0..14 bone index."""
    bl = raw_name.lower().split(':')[-1]
    if 'head' in bl:
        return 4
    if 'neck' in bl:
        return 3
    if 'spine2' in bl:
        return 2
    if 'spine' in bl:
        return 1
    if 'hips' in bl:
        return 0
    if 'left' in bl:
        if 'forearm' in bl or 'hand' in bl:
            return 6
        if 'arm' in bl or 'shoulder' in bl:
            return 5
        if 'upleg' in bl:
            return 9
        if 'leg' in bl:
            return 10
        if 'foot' in bl or 'toe' in bl:
            return 11
    if 'right' in bl:
        if 'forearm' in bl or 'hand' in bl:
            return 8
        if 'arm' in bl or 'shoulder' in bl:
            return 7
        if 'upleg' in bl:
            return 12
        if 'leg' in bl:
            return 13
        if 'foot' in bl or 'toe' in bl:
            return 14
    return 0


def parse_fbx_nodes(data: bytes):
    ver = struct.unpack('<I', data[23:27])[0]
    is64 = ver >= 7500
    pos = 27

    def read_prop(p):
        t = chr(data[p])
        p += 1
        if t == 'Y':
            return struct.unpack('<h', data[p:p + 2])[0], p + 2
        if t == 'C':
            return data[p] != 0, p + 1
        if t == 'I':
            return struct.unpack('<i', data[p:p + 4])[0], p + 4
        if t == 'F':
            return struct.unpack('<f', data[p:p + 4])[0], p + 4
        if t == 'D':
            return struct.unpack('<d', data[p:p + 8])[0], p + 8
        if t == 'L':
            return struct.unpack('<q', data[p:p + 8])[0], p + 8
        if t in 'SR':
            ln = struct.unpack('<I', data[p:p + 4])[0]
            return data[p + 4:p + 4 + ln], p + 4 + ln
        if t in 'fdilb':
            _, enc, comp_len = struct.unpack('<III', data[p:p + 12])
            p += 12
            raw = data[p:p + comp_len]
            p += comp_len
            if enc == 1:
                raw = zlib.decompress(raw)
            dt = {'f': '<f4', 'd': '<f8', 'i': '<i4', 'l': '<i8', 'b': '<u1'}[t]
            return np.frombuffer(raw, dtype=dt).copy(), p
        raise ValueError(f'Unknown FBX prop {t!r}')

    def read_node(p):
        hdr = 24 if is64 else 12
        end_off, num_props, _ = struct.unpack('<QQQ' if is64 else '<III', data[p:p + hdr])
        p += hdr
        nl = data[p]
        p += 1
        name = data[p:p + nl].decode('utf-8', 'replace')
        p += nl
        if end_off == 0:
            return None, p
        props = []
        for _ in range(num_props):
            v, p = read_prop(p)
            props.append(v)
        ch = []
        sent = 25 if is64 else 13
        while p < end_off - sent:
            c, p = read_node(p)
            if c is None:
                break
            ch.append(c)
        return (name, props, ch), end_off

    nodes = []
    while pos < len(data) - 25:
        n, pos = read_node(pos)
        if n is None:
            break
        nodes.append(n)
    return nodes


def find_nodes(nodes, target: str):
    out = []
    for n in nodes:
        if n[0] == target:
            out.append(n)
        out.extend(find_nodes(n[2], target))
    return out


def bake_character(
    fbx_path: Path,
    tex_path: Path,
    out_stem: str,
    target_height: float,
    strip_head: bool = False,
):
    nodes = parse_fbx_nodes(fbx_path.read_bytes())
    models = {}
    for m in find_nodes(nodes, 'Model'):
        uid = m[1][0]
        nm = m[1][1].decode('utf-8', 'replace').split('\x00')[0]
        models[uid] = nm
    sub_to_bone = {}
    for c in find_nodes(nodes, 'C'):
        if len(c[1]) >= 3 and c[1][0] == b'OO':
            child, parent = c[1][1], c[1][2]
            if child in models:
                sub_to_bone[parent] = models[child]

    geom = find_nodes(nodes, 'Geometry')[0]
    raw_verts = [c for c in geom[2] if c[0] == 'Vertices'][0][1][0].reshape(-1, 3).astype(np.float64)
    poly_idx = [c for c in geom[2] if c[0] == 'PolygonVertexIndex'][0][1][0]
    uvs = find_nodes(geom[2], 'UV')[0][1][0].reshape(-1, 2).astype(np.float64)
    uv_idx = find_nodes(geom[2], 'UVIndex')[0][1][0]

    nv = len(raw_verts)
    bone_w = np.zeros((nv, len(BONE_NAMES)), dtype=np.float64)
    raw_head_w = np.zeros(nv, dtype=np.float64)
    raw_neck_w = np.zeros(nv, dtype=np.float64)
    raw_sh_w = np.zeros(nv, dtype=np.float64)

    # Convert FBX (Forward=+X, Up=+Y, Right=+Z) -> Taiga (Right=+X, Up=+Y, Forward=+Z)
    min_y = float(raw_verts[:, 1].min())
    max_y = float(raw_verts[:, 1].max())
    scale = target_height / max(max_y - min_y, 1e-4)

    pts = np.zeros_like(raw_verts)
    pts[:, 0] = raw_verts[:, 2] * scale
    pts[:, 1] = (raw_verts[:, 1] - min_y) * scale
    pts[:, 2] = raw_verts[:, 0] * scale
    med_x = float(np.median(pts[:, 0]))
    med_z = float(np.median(pts[:, 2]))
    pts[:, 0] -= med_x
    pts[:, 2] -= med_z

    joints = np.zeros((len(BONE_NAMES), 3), dtype=np.float64)
    joint_found = np.zeros(len(BONE_NAMES), dtype=bool)
    raw_joint_map: dict[str, np.ndarray] = {}

    for d in find_nodes(nodes, 'Deformer'):
        uid = d[1][0]
        idx_n = [c for c in d[2] if c[0] == 'Indexes']
        w_n = [c for c in d[2] if c[0] == 'Weights']
        if not idx_n or not w_n:
            continue
        idxs = idx_n[0][1][0]
        ws = w_n[0][1][0].astype(np.float64)
        bname = sub_to_bone.get(uid, '')
        bl = bname.lower().split(':')[-1]

        bidx = map_mixamo_bone(bname)
        bone_w[idxs, bidx] += ws

        if 'head' in bl:
            raw_head_w[idxs] += ws
        if 'neck' in bl:
            raw_neck_w[idxs] += ws
        if 'shoulder' in bl:
            raw_sh_w[idxs] += ws

        tl = [c for c in d[2] if c[0] == 'TransformLink']
        if tl:
            mat = tl[0][1][0].reshape(4, 4)
            tx, ty, tz = float(mat[3, 0]), float(mat[3, 1]), float(mat[3, 2])
            jpos = np.array([tz * scale - med_x, (ty - min_y) * scale, tx * scale - med_z], dtype=np.float64)
            raw_joint_map[bl] = jpos

    # Populate canonical joint pivots from FBX TransformLink (with safe fallback to weighted centroid)
    for bi, key in PIVOT_BONE_KEYS.items():
        if key in raw_joint_map:
            joints[bi] = raw_joint_map[key]
            joint_found[bi] = True
        else:
            wcol = bone_w[:, bi]
            if float(wcol.sum()) > 1e-4:
                joints[bi] = (pts * wcol[:, None]).sum(axis=0) / float(wcol.sum())
                joint_found[bi] = True

    # Ensure Shoulder collar vertices blend cleanly with Chest (Spine2) so arm rotation never pinches torso!
    for bi in (5, 7):  # LeftUpperArm / RightUpperArm
        side_sign = -1.0 if bi == 5 else +1.0
        sh_x = abs(float(joints[bi, 0]))
        # Vertices strictly inboard of the shoulder joint keep most weight on Chest (2) for clean deltoid bend
        inboard = (bone_w[:, bi] > 0.01) & (pts[:, 0] * side_sign < sh_x * 0.88)
        if inboard.any():
            frac = np.clip((pts[inboard, 0] * side_sign - sh_x * 0.45) / max(sh_x * 0.43, 0.02), 0.0, 1.0)
            move = bone_w[inboard, bi] * (1.0 - frac)
            bone_w[inboard, bi] -= move
            bone_w[inboard, 2] += move

    # Normalize weights per vertex and keep top 4 bones
    top_bones = np.zeros((nv, 4), dtype=np.int32)
    top_weights = np.zeros((nv, 4), dtype=np.float64)
    for i in range(nv):
        row = bone_w[i]
        s = float(row.sum())
        if s < 1e-6:
            top_bones[i, 0] = 0
            top_weights[i, 0] = 1.0
        else:
            order = np.argsort(row)[::-1][:4]
            w4 = row[order]
            ws = float(w4.sum())
            top_bones[i] = order
            top_weights[i] = w4 / max(ws, 1e-9)

    # Ground feet strictly at y = 0.0 and shift joints by the exact same delta
    floor_y = float(pts[:, 1].min())
    pts[:, 1] -= floor_y
    joints[:, 1] -= floor_y

    # Measure exact natural upper-arm rest abduction angle from vertical (Left & Right average)
    lv = joints[6] - joints[5]
    rv = joints[8] - joints[7]
    ang_l = math.atan2(abs(float(lv[0])), max(1e-4, -float(lv[1])))
    ang_r = math.atan2(abs(float(rv[0])), max(1e-4, -float(rv[1])))
    rest_arm_rad = 0.5 * (ang_l + ang_r)

    # Measure torso waist/hip half-width so runtime solver guarantees positive arm clearance
    torso_mask = ((bone_w[:, 0] + bone_w[:, 1] + bone_w[:, 2]) > 0.5) & (pts[:, 1] > joints[0, 1] * 0.85) & (pts[:, 1] < joints[2, 1] * 1.02)
    torso_half_w = float(np.percentile(np.abs(pts[torso_mask, 0]), 95)) if torso_mask.any() else 0.17

    # Triangulate FBX polygons (fan) and flip winding because X<->Z swap mirrors handedness
    tris = []
    poly = []
    # For strip_head (first-person player_goth): remove ONLY Head + upper Neck (above collarbone),
    # keeping shoulders (y=1.42m), upper arms, forearms, hands, corset, legs, and boots 100% INTACT!
    neck_cut_y = float(joints[3, 1]) - 0.015 if strip_head else 999.0
    for slot, raw_vi in enumerate(poly_idx):
        vi = int(raw_vi)
        end = vi < 0
        if end:
            vi = -vi - 1
        uvi = int(uv_idx[slot]) if slot < len(uv_idx) else 0
        poly.append((vi, uvi))
        if end:
            for k in range(1, len(poly) - 1):
                a, b, c = poly[0], poly[k], poly[k + 1]
                if strip_head:
                    if any(
                        (raw_head_w[x[0]] > 0.10)
                        or (raw_neck_w[x[0]] > 0.35 and pts[x[0], 1] > neck_cut_y)
                        or (pts[x[0], 1] > neck_cut_y + 0.045)
                        for x in (a, b, c)
                    ):
                        continue
                tris.append((a, c, b))
            poly = []

    # Subtle dark collar cap over the trimmed neck opening for player_goth
    if strip_head and tris:
        kept_vis = sorted({vi for tri in tris for vi, _ in tri})
        rim_vis = [
            vi for vi in kept_vis
            if pts[vi, 1] > neck_cut_y - 0.08
            and (bone_w[vi, 5] + bone_w[vi, 6] + bone_w[vi, 7] + bone_w[vi, 8]) < 0.20
            and abs(pts[vi, 0]) < 0.13
        ]
        if len(rim_vis) >= 4:
            cx = float(np.mean(pts[rim_vis, 0]))
            cy = float(np.mean(pts[rim_vis, 1])) - 0.01
            cz = float(np.mean(pts[rim_vis, 2]))
            rim_uv_map = {}
            for tri in tris:
                for vi, uvi in tri:
                    if vi in rim_vis and vi not in rim_uv_map:
                        rim_uv_map[vi] = uvi
            cap_uvi = rim_uv_map.get(rim_vis[0], 0)
            center_vi = len(pts)
            pts = np.vstack([pts, np.array([[cx, cy, cz]], dtype=np.float64)])
            top_bones = np.vstack([top_bones, np.array([[2, 0, 0, 0]], dtype=np.int32)])
            top_weights = np.vstack([top_weights, np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)])
            rim_sorted = sorted(rim_vis, key=lambda vi: math.atan2(pts[vi, 2] - cz, pts[vi, 0] - cx))
            for idx_r in range(len(rim_sorted)):
                v0 = rim_sorted[idx_r]
                v1 = rim_sorted[(idx_r + 1) % len(rim_sorted)]
                tris.append(((center_vi, cap_uvi), (v1, rim_uv_map.get(v1, cap_uvi)), (v0, rim_uv_map.get(v0, cap_uvi))))

    # Smooth outward per-vertex normals in bind pose
    vnorm = np.zeros_like(pts)
    for (ia, _), (ib, _), (ic, _) in tris:
        fn = np.cross(pts[ib] - pts[ia], pts[ic] - pts[ia])
        vnorm[ia] += fn
        vnorm[ib] += fn
        vnorm[ic] += fn
    ln = np.linalg.norm(vnorm, axis=1, keepdims=True)
    vnorm = np.where(ln > 1e-7, vnorm / np.maximum(ln, 1e-7), np.array([0.0, 1.0, 0.0]))

    # Pack indexed vertex array: pos3, norm3, uv2, boneIdx4, boneWeight4 -> 16 float32 per vertex
    vert_map = {}
    out_verts = []
    out_idx = []
    for tri in tris:
        for vi, uvi in tri:
            key = (vi, uvi)
            if key not in vert_map:
                vert_map[key] = len(out_verts)
                u, v = uvs[uvi] if uvi < len(uvs) else (0.0, 0.0)
                b = top_bones[vi]
                w = top_weights[vi]
                out_verts.append((
                    pts[vi, 0], pts[vi, 1], pts[vi, 2],
                    vnorm[vi, 0], vnorm[vi, 1], vnorm[vi, 2],
                    u, 1.0 - v,
                    float(b[0]), float(b[1]), float(b[2]), float(b[3]),
                    float(w[0]), float(w[1]), float(w[2]), float(w[3]),
                ))
            out_idx.append(vert_map[key])

    v_arr = np.asarray(out_verts, dtype='f4')
    i_arr = np.asarray(out_idx, dtype='u4')

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_DIR / f'{out_stem}.npz',
        verts=v_arr,
        indices=i_arr,
        height=np.float32(target_height),
        joints=joints.astype('f4'),
        parents=BONE_PARENTS,
        rest_arm_rad=np.float32(rest_arm_rad),
        torso_half_w=np.float32(torso_half_w),
        rig_kind=np.array('humanoid'),
    )

    if tex_path is not None and tex_path.exists():
        dst_png = OUT_DIR / f'{out_stem}.png'
        if tex_path.resolve() != dst_png.resolve():
            im = Image.open(tex_path).convert('RGB').resize((256, 256), Image.Resampling.LANCZOS)
            im.save(dst_png, optimize=True)
    print(
        f'Baked {out_stem:14s}: verts={len(v_arr):4d} tris={len(i_arr)//3:4d} '
        f'h={target_height:.2f}m rest_arm={math.degrees(rest_arm_rad):.1f}deg torso_w={torso_half_w:.3f}m'
    )


def _parse_blend_sdna(data: bytes):
    """Parse uncompressed Blender 4.x little-endian 64-bit .blend SDNA blocks."""
    if not data.startswith(b'BLENDER'):
        raise ValueError('Not an uncompressed Blender file.')
    pos = 12
    blocks = []
    dna_block = None
    hdr_fmt = '<4sIQII'
    hdr_sz = struct.calcsize(hdr_fmt)
    while pos + hdr_sz <= len(data):
        code, size, old_ptr, sdna_idx, count = struct.unpack(hdr_fmt, data[pos:pos + hdr_sz])
        pos += hdr_sz
        payload = data[pos:pos + size]
        pos += size
        cname = code.rstrip(b'\x00').decode('latin1')
        blocks.append((cname, old_ptr, sdna_idx, count, payload))
        if cname == 'DNA1':
            dna_block = payload
        if cname == 'ENDB':
            break
    if dna_block is None:
        raise ValueError('Missing DNA1 block in .blend file.')

    def align4(x: int) -> int:
        return (x + 3) & ~3

    p = 8
    n_names = struct.unpack('<I', dna_block[p:p + 4])[0]
    p += 4
    names = []
    for _ in range(n_names):
        e = dna_block.index(b'\x00', p)
        names.append(dna_block[p:e].decode('latin1'))
        p = e + 1
    p = align4(p) + 4
    n_types = struct.unpack('<I', dna_block[p:p + 4])[0]
    p += 4
    types = []
    for _ in range(n_types):
        e = dna_block.index(b'\x00', p)
        types.append(dna_block[p:e].decode('latin1'))
        p = e + 1
    p = align4(p) + 4
    tlens = struct.unpack(f'<{n_types}H', dna_block[p:p + 2 * n_types])
    p += 2 * n_types
    p = align4(p) + 4
    n_strc = struct.unpack('<I', dna_block[p:p + 4])[0]
    p += 4
    structs = []
    for _ in range(n_strc):
        ti, nf = struct.unpack('<HH', dna_block[p:p + 4])
        p += 4
        fields = []
        off = 0
        for _ in range(nf):
            ft, fn = struct.unpack('<HH', dna_block[p:p + 4])
            p += 4
            fname = names[fn]
            is_ptr = ('*' in fname) or ('(' in fname)
            mult = 1
            for m in re.findall(r'\[(\d+)\]', fname):
                mult *= int(m)
            fsz = (8 if is_ptr else tlens[ft]) * mult
            fields.append((types[ft], fname, off, fsz, mult, is_ptr))
            off += fsz
        structs.append((types[ti], off, fields))
    return blocks, structs


def bake_scissors_blend(
    blend_path: Path,
    tex_path: Path,
    out_stem: str = 'roam_scissors',
    target_height: float = 2.35,
):
    """Extract the 15-bone rigged Scissor creature from Blender 4.x .blend into GPU-skinned .npz + PNG."""
    blocks, structs = _parse_blend_sdna(blend_path.read_bytes())
    by_ptr = {b[1]: b for b in blocks if b[1] != 0}
    id_sidx = next(i for i, s in enumerate(structs) if s[0] == 'ID')

    def gf(sidx: int, payload: bytes, idx: int, target: str):
        _, ssz, fields = structs[sidx]
        base = idx * ssz
        for _, fname, off, fsz, _, _ in fields:
            if fname.lstrip('*').split('[')[0] == target:
                return payload[base + off:base + off + fsz]
        return None

    # Armature object world offset (OBArmature is shifted +0.0884 in Blender Y relative to OBCube mesh)
    arm_loc = np.zeros(3, dtype=np.float64)
    for b in blocks:
        if b[2] < len(structs) and structs[b[2]][0] == 'Object':
            nm = gf(id_sidx, gf(b[2], b[4], 0, 'id'), 0, 'name').split(b'\x00')[0].decode('latin1')
            if 'Armature' in nm:
                arm_loc = np.array(struct.unpack('<3f', gf(b[2], b[4], 0, 'loc')), dtype=np.float64)

    # Original deform group names in mesh order
    dgroups = []
    for b in blocks:
        if b[2] < len(structs) and structs[b[2]][0] == 'bDeformGroup':
            dgroups.append(gf(b[2], b[4], 0, 'name').split(b'\x00')[0].decode('latin1'))

    # Armature bones (head & tail shifted into mesh object space)
    blend_bones = {}
    for b in blocks:
        if b[2] < len(structs) and structs[b[2]][0] == 'Bone':
            nm = gf(b[2], b[4], 0, 'name').split(b'\x00')[0].decode('latin1')
            ah = np.array(struct.unpack('<3f', gf(b[2], b[4], 0, 'arm_head')), dtype=np.float64) + arm_loc
            at = np.array(struct.unpack('<3f', gf(b[2], b[4], 0, 'arm_tail')), dtype=np.float64) + arm_loc
            blend_bones[nm] = (ah, at)

    # Topological 15-bone order so every parent index < child index:
    # Leg bones were extruded upward in Blender so their hip/knee pivots sit at `tail`, not `head`!
    # Scissor blades (Bone.009 & Bone.010) are re-parented to Upper Chest (2) so they ride with torso sway.
    SCISSOR_ORDER = (
        ('Bone',     -1, 'head'),  # 0  Root / Pelvis
        ('Bone.001',  0, 'head'),  # 1  Lower Spine
        ('Bone.002',  1, 'head'),  # 2  Upper Chest / Hunch
        ('Bone.003',  2, 'head'),  # 3  Extended Neck Stalk
        ('Bone.004',  3, 'head'),  # 4  Skull / Head Tip
        ('Bone.005',  2, 'head'),  # 5  Right Upper Arm (+X)
        ('Bone.006',  5, 'head'),  # 6  Right Forearm
        ('Bone.007',  2, 'head'),  # 7  Left Upper Arm (-X)
        ('Bone.008',  7, 'head'),  # 8  Left Forearm
        ('Bone.009',  2, 'head'),  # 9  Giant Scissor Blade A + Loops
        ('Bone.010',  2, 'head'),  # 10 Giant Scissor Blade B (Moving Cutter)
        ('Bone.013',  0, 'tail'),  # 11 Right Thigh (hip pivot = tail)
        ('Bone.011', 11, 'tail'),  # 12 Right Shin/Boot (knee pivot = tail)
        ('Bone.014',  0, 'tail'),  # 13 Left Thigh (hip pivot = tail)
        ('Bone.012', 13, 'tail'),  # 14 Left Shin/Boot (knee pivot = tail)
    )
    name_to_canon = {nm: ci for ci, (nm, _, _) in enumerate(SCISSOR_ORDER)}
    dgroup_to_canon = [name_to_canon.get(nm, 0) for nm in dgroups]
    scissor_parents = np.array([p for _, p, _ in SCISSOR_ORDER], dtype=np.int32)

    # Extract Mesh face offsets + CustomDataLayers (position, .corner_vert, UVMap, MDeformVert)
    poly_off = None
    for b in blocks:
        if b[2] < len(structs) and structs[b[2]][0] == 'Mesh':
            p_raw = gf(b[2], b[4], 0, 'poly_offset_indices') or gf(b[2], b[4], 0, 'face_offset_indices')
            fo_ptr = struct.unpack('<Q', p_raw)[0]
            poly_off = np.frombuffer(by_ptr[fo_ptr][4], dtype='<i4')

    raw_verts = corners = corner_uvs = dverts_b = None
    for lb in blocks:
        if lb[2] < len(structs) and structs[lb[2]][0] == 'CustomDataLayer':
            for k in range(lb[3]):
                lnm = gf(lb[2], lb[4], k, 'name').split(b'\x00')[0].decode('latin1')
                dptr = struct.unpack('<Q', gf(lb[2], lb[4], k, 'data'))[0]
                db = by_ptr.get(dptr)
                if db is None:
                    continue
                if lnm == 'position':
                    raw_verts = np.frombuffer(db[4], dtype='<f4').reshape(-1, 3).astype(np.float64)
                elif lnm == '.corner_vert':
                    corners = np.frombuffer(db[4], dtype='<i4')
                elif lnm == 'UVMap':
                    corner_uvs = np.frombuffer(db[4], dtype='<f4').reshape(-1, 2).astype(np.float64)
                elif structs[db[2]][0] == 'MDeformVert':
                    dverts_b = db

    nv = len(raw_verts)
    bone_w = np.zeros((nv, len(SCISSOR_ORDER)), dtype=np.float64)
    for i in range(nv):
        dw_ptr = struct.unpack('<Q', gf(dverts_b[2], dverts_b[4], i, 'dw'))[0]
        totw = struct.unpack('<i', gf(dverts_b[2], dverts_b[4], i, 'totweight'))[0]
        if dw_ptr in by_ptr and totw > 0:
            dwb = by_ptr[dw_ptr]
            for j in range(totw):
                dnr, wt = struct.unpack('<if', dwb[4][j * 8:(j + 1) * 8])
                if 0 <= dnr < len(dgroup_to_canon):
                    bone_w[i, dgroup_to_canon[dnr]] += wt

    # Pure proper rotation (+90/-90 X): Blender (+X, -Y fwd, +Z up) -> Taiga (+X, +Y up, +Z fwd), det = +1!
    min_z = float(raw_verts[:, 2].min())
    max_z = float(raw_verts[:, 2].max())
    scale = target_height / max(max_z - min_z, 1e-4)

    def to_taiga(v: np.ndarray) -> np.ndarray:
        return np.stack([v[..., 0], v[..., 2] - min_z, -v[..., 1]], axis=-1) * scale

    pts = to_taiga(raw_verts)
    # Center X & Z around the creature's standing pelvis/legs (NOT the 3m forward blades!)
    stance_mask = (bone_w[:, 0] + bone_w[:, 11] + bone_w[:, 12] + bone_w[:, 13] + bone_w[:, 14]) > 0.35
    cx = float(np.median(pts[stance_mask, 0])) if stance_mask.any() else 0.0
    cz = float(np.median(pts[stance_mask, 2])) if stance_mask.any() else 0.0
    pts[:, 0] -= cx
    pts[:, 2] -= cz

    joints = np.zeros((len(SCISSOR_ORDER), 3), dtype=np.float64)
    for ci, (bnm, _, pmode) in enumerate(SCISSOR_ORDER):
        ah, at = blend_bones[bnm]
        jp = to_taiga(ah if pmode == 'head' else at)
        jp[0] -= cx
        jp[2] -= cz
        joints[ci] = jp

    # Compute exact scissor-blade shear plane normal in Taiga space from Bone.009 & Bone.010 vectors!
    b9_h, b9_t = blend_bones['Bone.009']
    b10_h, b10_t = blend_bones['Bone.010']
    v9 = to_taiga(b9_t) - to_taiga(b9_h)
    v10 = to_taiga(b10_t) - to_taiga(b10_h)
    shear_axis = np.cross(v9, v10)
    sn = float(np.linalg.norm(shear_axis))
    shear_axis = (shear_axis / sn) if sn > 1e-5 else np.array([0.0, 1.0, 0.0])
    # Guarantee consistent sign (+Y upward component) so positive angle opens blade A outward cleanly
    if shear_axis[1] < 0.0:
        shear_axis = -shear_axis

    # Ground feet strictly at y = 0.0
    floor_y = float(pts[:, 1].min())
    pts[:, 1] -= floor_y
    joints[:, 1] -= floor_y

    # Top-4 normalized skin weights per vertex
    top_bones = np.zeros((nv, 4), dtype=np.int32)
    top_weights = np.zeros((nv, 4), dtype=np.float64)
    for i in range(nv):
        row = bone_w[i]
        s = float(row.sum())
        if s < 1e-6:
            top_bones[i, 0] = 0
            top_weights[i, 0] = 1.0
        else:
            order = np.argsort(row)[::-1][:4]
            w4 = row[order]
            top_bones[i] = order
            top_weights[i] = w4 / max(float(w4.sum()), 1e-9)

    # Fan-triangulate faces preserving exact CCW outward winding (verified signed volume > 0!)
    tris = []
    for fi in range(len(poly_off) - 1):
        s, e = int(poly_off[fi]), int(poly_off[fi + 1])
        for k in range(1, e - s - 1):
            c0, c1, c2 = s, s + k, s + k + 1
            tris.append(((int(corners[c0]), c0), (int(corners[c1]), c1), (int(corners[c2]), c2)))

    # Smooth outward vertex normals in bind pose
    vnorm = np.zeros_like(pts)
    for (ia, _), (ib, _), (ic, _) in tris:
        fn = np.cross(pts[ib] - pts[ia], pts[ic] - pts[ia])
        vnorm[ia] += fn
        vnorm[ib] += fn
        vnorm[ic] += fn
    ln = np.linalg.norm(vnorm, axis=1, keepdims=True)
    vnorm = np.where(ln > 1e-7, vnorm / np.maximum(ln, 1e-7), np.array([0.0, 1.0, 0.0]))

    vert_map = {}
    out_verts = []
    out_idx = []
    for tri in tris:
        for vi, ci in tri:
            u, v = (float(corner_uvs[ci, 0]), float(corner_uvs[ci, 1])) if corner_uvs is not None else (0.0, 0.0)
            key = (vi, round(u, 5), round(v, 5))
            if key not in vert_map:
                vert_map[key] = len(out_verts)
                b = top_bones[vi]
                w = top_weights[vi]
                out_verts.append((
                    pts[vi, 0], pts[vi, 1], pts[vi, 2],
                    vnorm[vi, 0], vnorm[vi, 1], vnorm[vi, 2],
                    u, 1.0 - v,
                    float(b[0]), float(b[1]), float(b[2]), float(b[3]),
                    float(w[0]), float(w[1]), float(w[2]), float(w[3]),
                ))
            out_idx.append(vert_map[key])

    v_arr = np.asarray(out_verts, dtype='f4')
    i_arr = np.asarray(out_idx, dtype='u4')

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_DIR / f'{out_stem}.npz',
        verts=v_arr,
        indices=i_arr,
        height=np.float32(target_height),
        joints=joints.astype('f4'),
        parents=scissor_parents,
        rest_arm_rad=np.float32(0.0),
        torso_half_w=np.float32(0.30),
        rig_kind=np.array('scissors'),
        shear_axis=shear_axis.astype('f4'),
    )

    if tex_path is not None and tex_path.exists():
        dst_png = OUT_DIR / f'{out_stem}.png'
        im = Image.open(tex_path).convert('RGB').resize((512, 512), Image.Resampling.LANCZOS)
        im.save(dst_png, optimize=True)
    print(
        f'Baked {out_stem:14s}: verts={len(v_arr):4d} tris={len(i_arr)//3:4d} '
        f'h={target_height:.2f}m z_span=[{pts[:,2].min():.2f}, {pts[:,2].max():.2f}] shear={shear_axis.round(2)}'
    )


def _find_7z() -> str:
    for p in (r'C:\Program Files\7-Zip\7z.exe', r'C:\Program Files (x86)\7-Zip\7z.exe', '7z'):
        if shutil.which(p) or Path(p).exists():
            return p
    raise FileNotFoundError('7z.exe not found; cannot extract archived FBX rigs.')


def main():
    zexe = _find_7z()
    with tempfile.TemporaryDirectory(prefix='taiga_chars_') as tmp:
        td = Path(tmp)
        subprocess.run(
            [zexe, 'e', '-y', '-r', str(ARCHIVE_DIR / 'normal_human_characters.7z'), 'Character_Female_08.*', f'-o{td}'],
            check=True, stdout=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                zexe, 'e', '-y', '-r', str(ARCHIVE_DIR / 'extra_killers_monsters.7z'),
                'Character_Killer_01.*',
                'Character_Killer_04.*',
                'Character_Killer_06.fbx',
                'Character_Monster_01.*',
                'Character_Monster_03.*',
                'Character_Monster_05.*',
                f'-o{td}',
            ],
            check=True, stdout=subprocess.DEVNULL,
        )

        # 1. First-person Goth Girl (untouched Character_Female_08.fbx, full shoulders & arms intact!)
        bake_character(
            td / 'Character_Female_08.fbx',
            td / 'Character_Female_08.png',
            'player_goth',
            target_height=1.74,
            strip_head=True,
        )
        # 2. Roaming Killers (4 distinct killer silhouettes & textures)
        bake_character(
            td / 'Character_Killer_06.fbx',
            OUT_DIR / 'roam_killer1.png',
            'roam_killer1',
            target_height=1.88,
            strip_head=False,
        )
        bake_character(
            td / 'Character_Killer_06.fbx',
            OUT_DIR / 'roam_killer2.png',
            'roam_killer2',
            target_height=1.92,
            strip_head=False,
        )
        bake_character(
            td / 'Character_Killer_01.fbx',
            td / 'Character_Killer_01.png',
            'roam_killer3',
            target_height=1.90,
            strip_head=False,
        )
        bake_character(
            td / 'Character_Killer_04.fbx',
            td / 'Character_Killer_04.png',
            'roam_killer4',
            target_height=1.86,
            strip_head=False,
        )
        # 3. Roaming Monsters (3 distinct monster silhouettes & textures)
        bake_character(
            td / 'Character_Monster_03.fbx',
            td / 'Character_Monster_03.png',
            'roam_monster',
            target_height=1.98,
            strip_head=False,
        )
        bake_character(
            td / 'Character_Monster_01.fbx',
            td / 'Character_Monster_01.png',
            'roam_monster2',
            target_height=2.02,
            strip_head=False,
        )
        bake_character(
            td / 'Character_Monster_05.fbx',
            td / 'Character_Monster_05.png',
            'roam_monster3',
            target_height=1.96,
            strip_head=False,
        )
        # 4. Unique Towering Scissor Creature from Archive/characters/Creature.zip (Blender 4.0 rigged mesh)
        czip = ARCHIVE_DIR / 'Creature.zip'
        if czip.exists():
            sc_dir = td / 'scissors'
            with zipfile.ZipFile(czip, 'r') as zf:
                zf.extractall(sc_dir)
            bake_scissors_blend(
                sc_dir / 'Creature' / 'scissors.blend',
                sc_dir / 'Creature' / 'Material_Base_color.png',
                out_stem='roam_scissors',
                target_height=2.35,
            )


if __name__ == '__main__':
    main()
