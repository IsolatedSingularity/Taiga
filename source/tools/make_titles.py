"""Generate ultra-high-resolution Deadlock 'Pocket'-style typography for 'Taiga' and 'Run'.

Faithfully mirrors Deadlock's Pocket wordmark (File:Pocket_name.svg):
  - Title Case ('Taiga' and 'Run')
  - Ultra-condensed skyscraper proportions (~2.2x tall-to-wide lowercase, ~60% x-height vs towering cap!)
  - Extreme high-contrast Art Deco / Didone strokes: heavy vertical stems, razor-thin hairline arches & serifs
  - Towering initial capital with sweeping diagonal wedge base serif & tight interlocking kerning
  - Razor-narrow vertical slit counters and steep chiseled diagonal terminal cuts
  - Rendered at 2400px+ ultra-high-res (2x supersampled) for glass-smooth 4K display!
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
TEX_DIR = ROOT / 'assets' / 'textures'
WHITE = (255, 255, 255, 255)
CLEAR = (0, 0, 0, 0)


def cubic(p0, p1, p2, p3, n=48):
    t = np.linspace(0.0, 1.0, n)[:, None]
    pts = (
        ((1 - t) ** 3) * np.array(p0, dtype=float)
        + 3 * ((1 - t) ** 2) * t * np.array(p1, dtype=float)
        + 3 * (1 - t) * (t ** 2) * np.array(p2, dtype=float)
        + (t ** 3) * np.array(p3, dtype=float)
    )
    return [tuple(p) for p in pts]


def hairline(draw, x0, x1, y, thick, fill=WHITE):
    draw.rectangle([x0, y - thick * 0.5, x1, y + thick * 0.5], fill=fill)


def pocket_wedge_stem(draw, x_l, x_r, y_top, y_bot, wedge_drop, wedge_out_l, serif_r, hair):
    """Pocket's signature towering vertical stem with asymmetric diagonal spear base serif."""
    pts = [
        (x_l, y_top),
        (x_r, y_top),
        (x_r, y_bot - hair * 0.5),
        (x_r + serif_r, y_bot - hair * 0.5),
        (x_r + serif_r, y_bot + hair * 0.5),
        (x_r + 2, y_bot + hair * 0.5),
        (x_l - wedge_out_l, y_bot + wedge_drop),
        (x_l, y_bot - wedge_drop * 0.08),
    ]
    draw.polygon(pts, fill=WHITE)


def draw_pill_bowl(draw, x0, y0, x1, y1, stem_w, arch_h, slit_frac=0.22):
    """Pocket's ultra-condensed skyscraper stadium/pill ring with razor-slit vertical counter."""
    w = x1 - x0
    h = y1 - y0
    cx = 0.5 * (x0 + x1)
    ry = min(h * 0.19, w * 0.55)

    outer = [
        *cubic((x0, y0 + ry), (x0, y0 + ry * 0.12), (cx - w * 0.28, y0), (cx, y0), 28),
        *cubic((cx, y0), (cx + w * 0.28, y0), (x1, y0 + ry * 0.12), (x1, y0 + ry), 28),
        (x1, y1 - ry),
        *cubic((x1, y1 - ry), (x1, y1 - ry * 0.12), (cx + w * 0.28, y1), (cx, y1), 28),
        *cubic((cx, y1), (cx - w * 0.28, y1), (x0, y1 - ry * 0.12), (x0, y1 - ry), 28),
    ]
    draw.polygon(outer, fill=WHITE)

    slit_w = max(w * slit_frac, w - 2.0 * stem_w)
    ix0 = cx - slit_w * 0.5
    ix1 = cx + slit_w * 0.5
    iy0 = y0 + arch_h
    iy1 = y1 - arch_h
    iry = min((iy1 - iy0) * 0.14, slit_w * 0.9)
    inner = [
        *cubic((ix0, iy0 + iry), (ix0, iy0), (cx, iy0), (cx, iy0), 16),
        *cubic((cx, iy0), (ix1, iy0), (ix1, iy0), (ix1, iy0 + iry), 16),
        (ix1, iy1 - iry),
        *cubic((ix1, iy1 - iry), (ix1, iy1), (cx, iy1), (cx, iy1), 16),
        *cubic((cx, iy1), (ix0, iy1), (ix0, iy1), (ix0, iy1 - iry), 16),
    ]
    draw.polygon(inner, fill=CLEAR)


def draw_pocket_a(draw, x0, x1, y_x, y_base, stem_w, hair):
    """Skyscraper ultra-condensed Pocket 'a': tangent hairline hood, sheared upper droplet, razor-slit lower bowl."""
    w = x1 - x0
    h = y_base - y_x
    cx = 0.5 * (x0 + x1)
    r_l = x1 - stem_w

    # Full-height condensed right stem seamlessly rising to the top arch tangent (zero notch!)
    ry_top = h * 0.16
    top_hood = [
        # Sweep smoothly from upper-left droplet up across hairline crown and straight down right stem!
        (x0 + w * 0.04, y_x + h * 0.25),
        *cubic((x0 + w * 0.04, y_x + h * 0.25), (x0 + w * 0.04, y_x), (cx - w * 0.08, y_x), (cx + w * 0.08, y_x), 28),
        *cubic((cx + w * 0.08, y_x), (x1, y_x), (x1, y_x + ry_top * 0.35), (x1, y_x + ry_top), 28),
        (x1, y_base),
        (r_l, y_base),
        (r_l, y_x + ry_top * 0.95),
        *cubic((r_l, y_x + ry_top * 0.95), (r_l, y_x + hair * 1.45), (cx, y_x + hair * 1.45), (x0 + w * 0.36, y_x + hair * 1.55), 24),
        (x0 + w * 0.36, y_x + h * 0.31),
        (x0 + w * 0.04, y_x + h * 0.25),
    ]
    draw.polygon(top_hood, fill=WHITE)

    # Lower condensed stadium bowl occupying bottom 56% of x-height
    by0 = y_x + h * 0.43
    by1 = y_base
    bh = by1 - by0
    bowl_out = [
        (r_l + 6, by0),
        *cubic((r_l + 6, by0), (x0 + w * 0.14, by0 - bh * 0.02), (x0, by0 + bh * 0.09), (x0, by0 + bh * 0.28), 28),
        (x0, by1 - bh * 0.24),
        *cubic((x0, by1 - bh * 0.24), (x0, by1 + bh * 0.02), (x0 + w * 0.22, by1 + bh * 0.02), (r_l + 6, by1 - bh * 0.04), 28),
        (r_l + 6, by1),
        (x1, by1),
        (x1, by0),
    ]
    draw.polygon(bowl_out, fill=WHITE)

    # Razor-narrow vertical slit counter inside lower bowl
    slit_w = w * 0.17
    mid_x = 0.5 * ((x0 + stem_w * 0.85) + r_l)
    ix0 = mid_x - slit_w * 0.5
    ix1 = mid_x + slit_w * 0.5
    iy0 = by0 + hair * 1.4
    iy1 = by1 - hair * 1.4
    iry = min((iy1 - iy0) * 0.18, slit_w * 0.9)
    bowl_in = [
        *cubic((ix0, iy0 + iry), (ix0, iy0), (mid_x, iy0), (mid_x, iy0), 16),
        *cubic((mid_x, iy0), (ix1, iy0), (ix1, iy0), (ix1, iy0 + iry), 16),
        (ix1, iy1 - iry),
        *cubic((ix1, iy1 - iry), (ix1, iy1), (mid_x, iy1), (mid_x, iy1), 16),
        *cubic((mid_x, iy1), (ix0, iy1), (ix0, iy1), (ix0, iy1 - iry), 16),
    ]
    draw.polygon(bowl_in, fill=CLEAR)

    hairline(draw, r_l - hair, x1 + w * 0.14, y_base - hair * 0.5, hair)


def draw_pocket_i(draw, x_c, y_x, y_base, stem_w, hair):
    """Skyscraper Pocket 'i': steep chiseled diagonal top peak + matching wedge tittle."""
    hw = stem_w * 0.5
    draw.polygon([
        (x_c - hw, y_x + stem_w * 0.95),
        (x_c + hw, y_x - stem_w * 0.15),
        (x_c + hw, y_base),
        (x_c - hw, y_base),
    ], fill=WHITE)
    hairline(draw, x_c - hw - stem_w * 0.36, x_c + hw + stem_w * 0.36, y_base - hair * 0.5, hair)

    # Tall razor-chiseled diagonal wedge tittle floating crisply above
    ty1 = y_x - stem_w * 0.95
    ty0 = ty1 - stem_w * 1.85
    draw.polygon([
        (x_c - hw * 0.98, ty0 + stem_w * 0.72),
        (x_c + hw * 0.98, ty0),
        (x_c + hw * 0.98, ty1 - stem_w * 0.55),
        (x_c - hw * 0.98, ty1),
    ], fill=WHITE)


def draw_pocket_g(draw, x0, x1, y_x, y_base, y_desc, stem_w, hair):
    """Skyscraper ultra-condensed Pocket 'g' with razor-slit upper bowl & chiseled J-descender."""
    w = x1 - x0
    r_l = x1 - stem_w
    draw_pill_bowl(draw, x0, y_x, x1, y_base, stem_w * 0.88, hair * 1.45, slit_frac=0.19)
    dh = y_desc - y_base
    pts = [
        (r_l, y_x + hair),
        (x1, y_x - stem_w * 0.16),
        (x1, y_desc - dh * 0.38),
        *cubic((x1, y_desc - dh * 0.38), (x1, y_desc + hair * 0.6), (x0 + w * 0.22, y_desc + hair * 0.6), (x0 + w * 0.03, y_desc - dh * 0.10), 28),
        (x0 + w * 0.03, y_desc - dh * 0.38),
        (x0 + w * 0.34, y_desc - dh * 0.24),
        *cubic((x0 + w * 0.34, y_desc - dh * 0.24), (x0 + w * 0.45, y_desc - hair * 1.45), (r_l, y_desc - hair * 1.45), (r_l, y_desc - dh * 0.38), 24),
    ]
    draw.polygon(pts, fill=WHITE)
    hairline(draw, x1 - hair, x1 + w * 0.16, y_x + hair * 0.7, hair)


def draw_pocket_u(draw, x0, x1, y_x, y_base, stem_w, hair):
    """Skyscraper ultra-condensed Pocket 'u' with steep chiseled stem peaks & hairline bottom curve."""
    w = x1 - x0
    h = y_base - y_x
    cx = 0.5 * (x0 + x1)
    u_pts = [
        (x0, y_x + stem_w * 0.78),
        (x0 + stem_w, y_x - stem_w * 0.12),
        (x0 + stem_w, y_base - h * 0.13),
        *cubic((x0 + stem_w, y_base - h * 0.13), (x0 + stem_w, y_base - hair * 1.45), (x1 - stem_w, y_base - hair * 1.45), (x1 - stem_w, y_base - h * 0.13), 24),
        (x1 - stem_w, y_x + stem_w * 0.78),
        (x1, y_x - stem_w * 0.12),
        (x1, y_base),
        (x1 - stem_w, y_base),
        (x1 - stem_w, y_base - hair * 1.1),
        *cubic((x1 - stem_w, y_base - hair * 1.1), (cx, y_base + hair * 0.55), (x0, y_base + hair * 0.45), (x0, y_base - h * 0.16), 28),
    ]
    draw.polygon(u_pts, fill=WHITE)
    hairline(draw, x1 - stem_w, x1 + w * 0.16, y_base - hair * 0.5, hair)


def draw_pocket_n(draw, x0, x1, y_x, y_base, stem_w, hair):
    """Skyscraper ultra-condensed Pocket 'n' with chiseled peak & razor-thin top arch."""
    w = x1 - x0
    h = y_base - y_x
    draw.polygon([
        (x0, y_x + stem_w * 0.78),
        (x0 + stem_w, y_x - stem_w * 0.14),
        (x0 + stem_w, y_base),
        (x0, y_base),
    ], fill=WHITE)
    hairline(draw, x0 - w * 0.14, x0 + stem_w + w * 0.10, y_base - hair * 0.5, hair)

    r_pts = [
        (x0 + stem_w - 4, y_x + h * 0.10),
        *cubic((x0 + stem_w - 4, y_x + h * 0.10), (x0 + stem_w + w * 0.10, y_x - hair * 0.35), (x1, y_x - hair * 0.35), (x1, y_x + h * 0.15), 28),
        (x1, y_base),
        (x1 - stem_w, y_base),
        (x1 - stem_w, y_x + h * 0.13),
        *cubic((x1 - stem_w, y_x + h * 0.13), (x1 - stem_w, y_x + hair * 1.45), (x0 + stem_w + w * 0.04, y_x + hair * 1.48), (x0 + stem_w - 4, y_x + h * 0.16), 28),
    ]
    draw.polygon(r_pts, fill=WHITE)
    hairline(draw, x1 - stem_w - w * 0.10, x1 + w * 0.16, y_base - hair * 0.5, hair)


def build_taiga_pocket(out_path: Path = TEX_DIR / 'taiga_title.png'):
    S = 2
    W, H = 2200, 1400
    img = Image.new('RGBA', (W * S, H * S), CLEAR)
    draw = ImageDraw.Draw(img)

    # Skyscraper Pocket vertical rhythm: cap height = 980, lowercase x-height = 590 (~60% of cap!)
    y_cap = 75 * S
    y_base = 1055 * S
    y_x = 465 * S
    y_desc = 1310 * S
    cap_stem = 128 * S
    lc_stem = 104 * S
    hair = 16 * S

    # Towering capital 'T' with Pocket's signature sweeping diagonal spear foot
    tx_c = 385 * S
    pocket_wedge_stem(
        draw, tx_c - cap_stem * 0.5, tx_c + cap_stem * 0.5, y_cap, y_base,
        wedge_drop=112 * S, wedge_out_l=138 * S, serif_r=64 * S, hair=hair,
    )
    bar_l, bar_r = 110 * S, 690 * S
    hairline(draw, bar_l, bar_r, y_cap + hair * 0.5, hair * 1.15)
    # Razor-angled hanging editorial brackets
    draw.polygon([
        (bar_l, y_cap), (bar_l + 76 * S, y_cap),
        (bar_l + 22 * S, y_cap + 215 * S), (bar_l - 8 * S, y_cap + 240 * S),
    ], fill=WHITE)
    draw.polygon([
        (bar_r - 76 * S, y_cap), (bar_r, y_cap),
        (bar_r + 8 * S, y_cap + 240 * S), (bar_r - 22 * S, y_cap + 215 * S),
    ], fill=WHITE)

    # Tightly kerned skyscraper lowercase 'a', 'i', 'g', 'a' (each ~2.1x tall to wide!)
    draw_pocket_a(draw, 585 * S, 890 * S, y_x, y_base, lc_stem, hair)
    draw_pocket_i(draw, 1025 * S, y_x, y_base, lc_stem, hair)
    draw_pocket_g(draw, 1165 * S, 1480 * S, y_x, y_base, y_desc, lc_stem, hair)
    draw_pocket_a(draw, 1575 * S, 1880 * S, y_x, y_base, lc_stem, hair)

    final = img.resize((W, H), Image.Resampling.LANCZOS)
    bbox = final.getbbox()
    if bbox:
        pad = 32
        final = final.crop((max(0, bbox[0] - pad), max(0, bbox[1] - pad), min(W, bbox[2] + pad), min(H, bbox[3] + pad)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final.save(out_path, optimize=True)
    print(f'Generated Pocket-style Taiga: {out_path} ({final.size[0]}x{final.size[1]} RGBA)')


def build_run_pocket(out_path: Path = TEX_DIR / 'run_title.png'):
    S = 2
    W, H = 1900, 1400
    img = Image.new('RGBA', (W * S, H * S), CLEAR)
    draw = ImageDraw.Draw(img)

    y_cap = 75 * S
    y_base = 1135 * S
    y_x = 495 * S      # ~60% of towering R height!
    cap_stem = 148 * S
    lc_stem = 122 * S
    hair = 17 * S

    # Towering ultra-condensed capital 'R' modeled directly on Pocket's 'P' + fierce editorial leg!
    rx_l = 240 * S
    rx_r = rx_l + cap_stem
    pocket_wedge_stem(
        draw, rx_l, rx_r, y_cap, y_base,
        wedge_drop=125 * S, wedge_out_l=155 * S, serif_r=68 * S, hair=hair,
    )
    hairline(draw, rx_l - 88 * S, rx_r + 12 * S, y_cap + hair * 0.5, hair * 1.1)

    # Tall ultra-narrow rectangular-oval bowl (exact match to Pocket's 'P' proportions!)
    bowl_top = y_cap
    bowl_bot = 550 * S
    bowl_r = 685 * S
    bowl_cheek = 138 * S
    draw.polygon([
        (rx_r - 6, bowl_top),
        (bowl_r - 115 * S, bowl_top),
        *cubic((bowl_r - 115 * S, bowl_top), (bowl_r, bowl_top), (bowl_r, bowl_top + 48 * S), (bowl_r, bowl_top + 110 * S), 28),
        (bowl_r, bowl_bot - 110 * S),
        *cubic((bowl_r, bowl_bot - 110 * S), (bowl_r, bowl_bot - 42 * S), (bowl_r - 22 * S, bowl_bot), (bowl_r - 130 * S, bowl_bot), 28),
        (rx_r - 6, bowl_bot),
    ], fill=WHITE)

    ix0, ix1 = rx_r, bowl_r - bowl_cheek
    iy0, iy1 = bowl_top + hair * 1.35, bowl_bot - hair * 1.35
    draw.polygon([
        (ix0, iy0), (ix1 - 20 * S, iy0),
        *cubic((ix1 - 20 * S, iy0), (ix1, iy0), (ix1, iy0 + 24 * S), (ix1, iy0 + 50 * S), 16),
        (ix1, iy1 - 50 * S),
        *cubic((ix1, iy1 - 50 * S), (ix1, iy1 - 22 * S), (ix1 - 20 * S, iy1), (ix1 - 38 * S, iy1), 16),
        (ix0, iy1),
    ], fill=CLEAR)

    # Sharp heavy editorial diagonal leg kicking out beneath R's bowl (echoing Pocket's 'k' foot!)
    draw.polygon([
        (rx_r + 120 * S, bowl_bot - hair * 0.8),
        (bowl_r - 36 * S, bowl_bot - hair * 0.8),
        *cubic((bowl_r - 36 * S, bowl_bot - hair * 0.8), (bowl_r + 8 * S, bowl_bot + 165 * S), (bowl_r + 36 * S, y_base - 110 * S), (bowl_r + 100 * S, y_base), 24),
        (bowl_r - 48 * S, y_base),
        *cubic((bowl_r - 48 * S, y_base), (bowl_r - 78 * S, y_base - 125 * S), (rx_r + 150 * S, bowl_bot + 180 * S), (rx_r + 120 * S, bowl_bot - hair * 0.8), 24),
    ], fill=WHITE)
    hairline(draw, bowl_r - 65 * S, bowl_r + 135 * S, y_base - hair * 0.5, hair)

    # Tightly packed ultra-condensed skyscraper 'u' and 'n' right beside R!
    draw_pocket_u(draw, 840 * S, 1185 * S, y_x, y_base, lc_stem, hair)
    draw_pocket_n(draw, 1285 * S, 1635 * S, y_x, y_base, lc_stem, hair)

    final = img.resize((W, H), Image.Resampling.LANCZOS)
    bbox = final.getbbox()
    if bbox:
        pad = 32
        final = final.crop((max(0, bbox[0] - pad), max(0, bbox[1] - pad), min(W, bbox[2] + pad), min(H, bbox[3] + pad)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final.save(out_path, optimize=True)
    print(f'Generated Pocket-style Run:   {out_path} ({final.size[0]}x{final.size[1]} RGBA)')


def main():
    build_taiga_pocket()
    build_run_pocket()


if __name__ == '__main__':
    main()
