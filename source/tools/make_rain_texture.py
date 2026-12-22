"""Generate a 512x512 seamless multi-channel volumetric rain-sheet texture (source/assets/rain_sheet.png).
Channels:
  R = dense fine rainfall sheets (mid/far curtains with clumped natural pockets)
  G = medium irregular droplet streaks with subtle refractive brighter bottom beads
  B = sparse heavier near-field drops with organic clump gaps
  A = soft smooth streak-envelope mist for sweeping storm curtains
"""
from pathlib import Path
import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent.parent / 'assets' / 'textures' / 'rain_sheet.png'


def make_rain_sheet(size: int = 512):
    rng = np.random.default_rng(20261225)
    grid = np.zeros((size, size, 4), dtype=np.float32)

    def paint_streaks(ch: int, count: int, len_range, rad_range, clump_centers: int, intensity: float):
        # Cluster drops around organic squall clumps so concentration varies naturally across the tile!
        cxs = rng.uniform(0.0, size, clump_centers)
        cys = rng.uniform(0.0, size, clump_centers)
        buf = np.zeros((size, size), dtype=np.float32)
        for _ in range(count):
            if rng.random() < 0.72:
                ci = rng.randrange(clump_centers) if hasattr(rng, 'randrange') else int(rng.integers(0, clump_centers))
                cx = (cxs[ci] + rng.normal(0.0, size * 0.085)) % size
                cy = (cys[ci] + rng.normal(0.0, size * 0.14)) % size
            else:
                cx = rng.uniform(0.0, size)
                cy = rng.uniform(0.0, size)
            slen = int(rng.uniform(*len_range))
            rad = rng.uniform(*rad_range)
            amp = rng.uniform(0.42, 1.0) * intensity
            # Tiny per-drop organic horizontal sway so streaks aren't sterile CAD lines
            sway = rng.uniform(-0.85, 0.85)
            # Paint vertically with exact periodic wrap in X and Y
            iy0 = int(cy)
            half_x = max(2, int(np.ceil(rad * 2.8)))
            t = np.linspace(0.0, 1.0, slen, dtype=np.float32)
            # Soft feathered upper tail, subtle refractive bead at bottom (t ~ 0.86)
            v_prof = (np.sin(np.clip(t / 0.82, 0.0, 1.0) * np.pi * 0.5) ** 1.35) * np.clip((1.0 - t) / 0.16, 0.0, 1.0)
            v_prof *= 0.65 + 0.55 * np.exp(-((t - 0.84) / 0.14) ** 2)
            for k in range(slen):
                yy = (iy0 + k) % size
                x_center = cx + sway * t[k]
                ix_c = int(np.floor(x_center))
                for dx in range(-half_x, half_x + 1):
                    xx = (ix_c + dx) % size
                    dist_x = (ix_c + dx) - x_center
                    w = float(np.exp(-(dist_x * dist_x) / max(0.28, rad * rad))) * float(v_prof[k]) * amp
                    if w > 0.002:
                        buf[yy, xx] = min(1.0, buf[yy, xx] + w)
        grid[:, :, ch] = np.clip(buf, 0.0, 1.0)

    paint_streaks(0, count=900, len_range=(18, 46), rad_range=(0.70, 1.15), clump_centers=14, intensity=0.58)
    paint_streaks(1, count=460, len_range=(28, 66), rad_range=(0.80, 1.30), clump_centers=10, intensity=0.72)
    paint_streaks(2, count=195, len_range=(36, 84), rad_range=(0.85, 1.45), clump_centers=7, intensity=0.86)

    # Channel A: clean anisotropic vertical rain-curtain mist aligned to streak density (ZERO blotchy circular clouds!)
    col_density = np.mean(grid[:, :, 0] * 0.55 + grid[:, :, 1] * 0.45, axis=0)
    # Periodic horizontal smooth over ~19 px so sheets form soft vertical squall ribbons
    k_w = 25
    kx = np.linspace(-2.2, 2.2, k_w, dtype=np.float32)
    kern = np.exp(-0.5 * kx * kx)
    kern /= kern.sum()
    padded = np.concatenate([col_density[-k_w:], col_density, col_density[:k_w]])
    ribbon_x = np.convolve(padded, kern, mode='same')[k_w:-k_w]
    ribbon_x = (ribbon_x - ribbon_x.min()) / max(float(ribbon_x.max() - ribbon_x.min()), 1e-5)
    yy = np.linspace(0.0, 2.0 * np.pi, size, endpoint=False, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 2.0 * np.pi, size, endpoint=False, dtype=np.float32)[None, :]
    v_mod = 0.78 + 0.14 * np.sin(yy * 2.0 + xx * 1.0) + 0.08 * np.cos(yy * 3.0 - xx * 2.0)
    veil = (0.10 + 0.36 * ribbon_x[None, :]) * v_mod
    grid[:, :, 3] = np.clip(veil, 0.04, 0.52)

    img = Image.fromarray((grid * 255.0).astype(np.uint8), mode='RGBA')
    img.save(OUT, optimize=True)
    print(f'Saved seamless multi-layer {OUT} ({OUT.stat().st_size / 1024:.1f} KB)')


if __name__ == '__main__':
    make_rain_sheet()
