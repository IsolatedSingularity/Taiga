r"""Import skeletal animations from Meshy.ai Animate or Mixamo `.glb` exports into Taiga's 15-bone rig.

Usage:
  1. Export any humanoid/horror animation as `.glb` from https://www.meshy.ai/workspace?sidebar=animate
     (or Mixamo converted to `.glb`) and drop it into `source/raw_animations/` named by role:
       - `monster_walk.glb`  (replaces Monster walking/lurching gait)
       - `monster_idle.glb`  (replaces Monster idle/staring body posture)
       - `killer_walk.glb`   (replaces Killer stalking gait)
       - `killer_idle.glb`   (replaces Killer idle posture)
       - `horror_walk.glb`   (fallback walk clip for all monsters & killers)
  2. Run:
       .\work\venv\Scripts\python.exe .\source\tools\import_animations.py
  3. Baked clips are saved to `source/assets/chars/anims/*.npz` and automatically picked up at runtime
     by `CharacterRig`, with live eye-tracking, tree-peek leans, broken-neck tilts & Dark Mode
     Silent Hill head-shaking layered seamlessly on top!
"""
from __future__ import annotations
import json
import math
import struct
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / 'raw_animations'
OUT_DIR = ROOT / 'assets' / 'chars' / 'anims'
NUM_BONES = 15

# Canonical 15-bone mapping matching Meshy.ai / Mixamo / Blender humanoid bone naming
def map_humanoid_bone(raw_name: str) -> int | None:
    bl = raw_name.lower().split(':')[-1].replace('_', '').replace('-', '').replace('.', '')
    if 'head' in bl and 'end' not in bl:
        return 4
    if 'neck' in bl:
        return 3
    if 'spine2' in bl or 'chest' in bl or 'upperchest' in bl:
        return 2
    if 'spine' in bl:
        return 1
    if 'hips' in bl or 'pelvis' in bl:
        return 0
    is_l = bl.startswith('left') or bl.endswith('l') or 'left' in bl
    is_r = bl.startswith('right') or bl.endswith('r') or 'right' in bl
    if is_l and not is_r:
        if 'forearm' in bl or 'lowerarm' in bl:
            return 6
        if 'upperarm' in bl or 'arm' in bl:
            if 'shoulder' not in bl and 'hand' not in bl:
                return 5
        if 'upleg' in bl or 'thigh' in bl or 'upperleg' in bl:
            return 9
        if 'lowerleg' in bl or 'shin' in bl or 'calf' in bl or bl == 'leftleg':
            return 10
        if 'foot' in bl:
            return 11
    if is_r and not is_l:
        if 'forearm' in bl or 'lowerarm' in bl:
            return 8
        if 'upperarm' in bl or 'arm' in bl:
            if 'shoulder' not in bl and 'hand' not in bl:
                return 7
        if 'upleg' in bl or 'thigh' in bl or 'upperleg' in bl:
            return 12
        if 'lowerleg' in bl or 'shin' in bl or 'calf' in bl or bl == 'rightleg':
            return 13
        if 'foot' in bl:
            return 14
    return None


def _quat_to_mat3(q: np.ndarray) -> np.ndarray:
    """Convert glTF quaternion (x, y, z, w) -> 3x3 float64 rotation matrix."""
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-8:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),       2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w),       2.0 * (y * z + x * w),       1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def _read_accessor(gltf: dict, bin_blob: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf['accessors'][acc_idx]
    bv = gltf['bufferViews'][acc['bufferView']]
    comp_map = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}
    num_map = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}
    dtype = np.dtype(comp_map[acc['componentType']])
    comps = num_map[acc['type']]
    count = int(acc['count'])
    offset = int(bv.get('byteOffset', 0)) + int(acc.get('byteOffset', 0))
    stride = int(bv.get('byteStride', comps * dtype.itemsize))
    elem_bytes = comps * dtype.itemsize
    if stride == elem_bytes:
        arr = np.frombuffer(bin_blob, dtype=dtype, count=count * comps, offset=offset).reshape(count, comps)
    else:
        rows = [np.frombuffer(bin_blob, dtype=dtype, count=comps, offset=offset + i * stride) for i in range(count)]
        arr = np.vstack(rows)
    return arr.astype(np.float64) if comps > 1 else arr[:, 0].astype(np.float64)


def bake_glb_animation(glb_path: Path, out_npz: Path, fps: float = 30.0) -> dict:
    """Parse a glTF 2.0 `.glb` file (Meshy.ai Animate / Mixamo) and bake delta bone rotations into `.npz`."""
    raw = glb_path.read_bytes()
    magic, version, _ = struct.unpack_from('<III', raw, 0)
    if magic != 0x46546C67:
        raise ValueError(f'{glb_path.name} is not a valid binary glTF (.glb) file!')
    pos = 12
    gltf = None
    bin_blob = b''
    while pos < len(raw):
        clen, ctype = struct.unpack_from('<II', raw, pos)
        pos += 8
        chunk = raw[pos:pos + clen]
        pos += clen
        if ctype == 0x4E4F534A:  # JSON
            gltf = json.loads(chunk.decode('utf-8'))
        elif ctype == 0x004E4942:  # BIN
            bin_blob = chunk
    if not gltf or not gltf.get('animations'):
        raise ValueError(f'{glb_path.name} contains no skeletal animations!')

    nodes = gltf.get('nodes', [])
    anim = gltf['animations'][0]
    samplers = anim['samplers']

    # Map glTF node index -> canonical 0..14 bone index & rest local rotation
    node_to_bone: dict[int, int] = {}
    rest_rot: dict[int, np.ndarray] = {}
    rest_trans: dict[int, np.ndarray] = {}
    for ni, nd in enumerate(nodes):
        bidx = map_humanoid_bone(nd.get('name', ''))
        if bidx is not None and bidx not in node_to_bone.values():
            node_to_bone[ni] = bidx
        q0 = np.array(nd.get('rotation', [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)
        rest_rot[ni] = _quat_to_mat3(q0)
        rest_trans[ni] = np.array(nd.get('translation', [0.0, 0.0, 0.0]), dtype=np.float64)

    # Extract keyframe channels per canonical bone
    rot_tracks: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    hips_trans_track: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    duration = 0.0
    for ch in anim.get('channels', []):
        tgt = ch.get('target', {})
        ni = tgt.get('node')
        path = tgt.get('path')
        if ni not in node_to_bone:
            continue
        bidx = node_to_bone[ni]
        samp = samplers[ch['sampler']]
        times = _read_accessor(gltf, bin_blob, samp['input'])
        vals = _read_accessor(gltf, bin_blob, samp['output'])
        if samp.get('interpolation') == 'CUBICSPLINE':
            # Middle triplet element is value
            vals = vals.reshape(len(times), 3, -1)[:, 1, :]
        if len(times):
            duration = max(duration, float(times[-1]))
        if path == 'rotation':
            rot_tracks[bidx] = (times, vals, rest_rot[ni])
        elif path == 'translation' and bidx == 0:
            hips_trans_track = (times, vals, rest_trans[ni])

    if duration <= 0.01:
        raise ValueError(f'{glb_path.name} animation has zero duration!')

    n_frames = max(8, int(round(duration * fps)))
    sample_ts = np.linspace(0.0, duration, n_frames, endpoint=False)
    local_rots = np.broadcast_to(np.eye(3, dtype=np.float32), (n_frames, NUM_BONES, 3, 3)).copy()
    root_y = np.zeros(n_frames, dtype=np.float32)

    # Bake retarget-safe delta rotations R_delta = R_anim * R_rest^T so any Meshy/Mixamo clip fits all Taiga rigs!
    for bidx, (ts, qs, R0) in rot_tracks.items():
        R0_inv = R0.T
        for fi, t_s in enumerate(sample_ts):
            idx = int(np.searchsorted(ts, t_s, side='right')) - 1
            idx = max(0, min(len(ts) - 1, idx))
            nxt = min(len(ts) - 1, idx + 1)
            if nxt > idx and ts[nxt] > ts[idx]:
                alpha = (t_s - ts[idx]) / (ts[nxt] - ts[idx])
                q0, q1 = qs[idx], qs[nxt]
                if float(np.dot(q0, q1)) < 0.0:
                    q1 = -q1
                q = q0 * (1.0 - alpha) + q1 * alpha
            else:
                q = qs[idx]
            R_anim = _quat_to_mat3(q)
            local_rots[fi, bidx] = (R_anim @ R0_inv).astype(np.float32)

    if hips_trans_track is not None:
        ts, vs, t0 = hips_trans_track
        ys = np.interp(sample_ts, ts, vs[:, 1])
        # Center vertical bob around mean height so feet stay grounded on snow
        root_y = np.clip((ys - float(np.mean(ys))), -0.18, 0.18).astype(np.float32)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_npz),
        local_rots=local_rots,
        root_y=root_y,
        duration=np.float32(duration),
        fps=np.float32(fps),
    )
    return {'file': out_npz.name, 'frames': n_frames, 'duration': round(duration, 3), 'bones_mapped': len(rot_tracks)}


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    glbs = sorted(RAW_DIR.glob('*.glb'))
    if not glbs:
        print(f'No .glb animations found in {RAW_DIR}. Drop Meshy.ai Animate / Mixamo .glb clips there and re-run!')
        return
    for p in glbs:
        info = bake_glb_animation(p, OUT_DIR / f'{p.stem.lower()}.npz')
        print(f"  Baked {p.name} -> {info['file']} ({info['frames']} frames, {info['duration']}s, {info['bones_mapped']}/15 bones)")


if __name__ == '__main__':
    main()
