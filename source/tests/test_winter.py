"""Regression & parity tests for the multi-biome, 6-weather hybrid winter & horror engine."""
import os
os.environ['SDL_AUDIODRIVER'] = 'dummy'
from pathlib import Path
import math
import wave
import numpy as np
import pygame
import pytest

from biomes import (
    BIOME_LABELS,
    biome_macro_height,
    walkable_height,
    is_on_ice,
    surface_kind,
    shelter_factor,
    spawn_view,
    resolve_outpost_collision,
    lantern_world_pos,
    LAKE_LEVEL,
)
from weather import WinterWeatherCycle
from meshes import (
    build_clipmap_mesh,
    build_ice_mesh,
    build_spruce_mesh,
    build_pine_mesh,
    build_rock_mesh,
    build_cairn_mesh,
    build_outpost_mesh,
    BiomeScatter,
)
from sky_control import FieldUI, GROUND, MUTED, SELECTED
from preferences import DEFAULTS
from char_anim import CharacterRig, B_L_FARM, B_R_FARM, B_HIPS, B_SPINE, B_CHEST

ROOT = Path(__file__).resolve().parent.parent
AMB_DIR = ROOT / 'assets' / 'audio' / 'ambience'
FOLEY_DIR = ROOT / 'assets' / 'audio' / 'foley'
HORROR_DIR = ROOT / 'assets' / 'audio' / 'horror'
VOICES_DIR = ROOT / 'assets' / 'audio' / 'voices'
TEX_DIR = ROOT / 'assets' / 'textures'
CHAR_DIR = ROOT / 'assets' / 'chars'


def test_six_weather_presets_morph_continuously_and_interrupt_cleanly():
    c = WinterWeatherCycle(0)
    assert len(c.labels) == 6
    assert c.index == 0 and c.progress == 1.0
    c.select(3)
    assert c.progress == 0.0
    c.update(6.0)
    mid = (c.overcast, c.snowfall, c.whiteout, c.sun_elevation_deg)
    c.select(5)
    assert (c.overcast, c.snowfall, c.whiteout, c.sun_elevation_deg) == mid
    c.update(20.0)
    assert c.progress == 1.0 and c.index == 5
    assert c.aurora == pytest.approx(1.0) and c.snowfall == pytest.approx(0.0)


@pytest.mark.parametrize('biome_id', range(len(BIOME_LABELS)))
def test_biome_spawn_is_walkable_and_unobstructed(biome_id):
    sx, sz, yaw, pitch = spawn_view(biome_id)
    h = walkable_height(sx, sz, biome_id)
    assert math.isfinite(h)
    scatter = BiomeScatter()
    pos = np.array([sx, h + 1.68, sz], dtype=float)
    resolved, _, hit_prop = scatter.canopy_and_collide(biome_id, pos)
    assert not hit_prop, f'Spawn collides with prop in biome {biome_id}'
    resolved2, hit_wall = resolve_outpost_collision(resolved, biome_id)
    assert not hit_wall, f'Spawn collides with outpost wall in biome {biome_id}'


def test_frozen_lake_surface_and_outpost_shelter_and_collision():
    assert is_on_ice(0.0, 0.0, 1)
    assert surface_kind(0.0, 0.0, 1) == 'ice'
    assert walkable_height(0.0, 0.0, 1) == pytest.approx(LAKE_LEVEL)
    assert surface_kind(11.0, -210.7, 1) == 'wood'
    assert walkable_height(11.0, -210.7, 1) > LAKE_LEVEL + 0.35
    assert surface_kind(0.0, 0.0, 3) == 'wood'
    assert shelter_factor(0.0, walkable_height(0.0, 0.0, 3) + 1.6, 0.0, 3) > 0.9
    assert lantern_world_pos(3)[1] > walkable_height(0.0, 0.0, 3)
    inside_wall = np.array([0.0, 1.7, -3.6], dtype=float)
    pushed, hit = resolve_outpost_collision(inside_wall, 3)
    assert hit and abs(pushed[2] - (-3.6)) > 0.4
    in_hearth = np.array([0.2, 1.7, 3.35], dtype=float)
    pushed_h, hit_h = resolve_outpost_collision(in_hearth, 3)
    assert hit_h and math.hypot(pushed_h[0], pushed_h[2] - 3.35) >= 1.30


def test_procedural_meshes_are_finite_and_indexed():
    for builder in (build_clipmap_mesh, build_ice_mesh, build_spruce_mesh, build_pine_mesh, build_rock_mesh, build_cairn_mesh, build_outpost_mesh):
        v, idx = builder()
        assert len(v) > 0 and len(idx) > 0 and len(idx) % 3 == 0
        assert np.isfinite(v).all()
        assert int(idx.max()) < len(v)


def test_cpu_and_gpu_biome_height_agree_across_all_biomes():
    import moderngl
    from snow import ROOT as SROOT
    from world import landscape_data
    pygame.init()
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
    pygame.display.set_mode((160, 120), pygame.OPENGL | pygame.DOUBLEBUF | pygame.HIDDEN, vsync=0)
    try:
        ctx = moderngl.create_context(require=330)
        land = landscape_data()
        tex = ctx.texture((1024, 1024), 3, land.tobytes(), dtype='f4')
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        vs = '\n'.join([
            '#version 330',
            'uniform sampler2D landscape;',
            (SROOT / 'shaders' / 'biome_terrain.glsl').read_text(encoding='utf-8-sig'),
            'in vec2 pt; out float out_h;',
            'void main(){ out_h = biomeMacroHeight(pt, biomeId); gl_Position = vec4(0.); }',
        ])
        prog = ctx.program(vertex_shader=vs, varyings=['out_h'])
        prog['landscape'] = 0
        tex.use(0)
        pts = np.random.default_rng(42).uniform(-450, 450, (512, 2)).astype('f4')
        vbo = ctx.buffer(pts.tobytes())
        out = ctx.buffer(reserve=len(pts) * 4)
        vao = ctx.simple_vertex_array(prog, vbo, 'pt')
        for b in range(len(BIOME_LABELS)):
            prog['biomeId'] = b
            vao.transform(out, mode=moderngl.POINTS, vertices=len(pts))
            gpu_h = np.frombuffer(out.read(), dtype='f4')
            cpu_h = biome_macro_height(pts[:, 0], pts[:, 1], b)
            max_err = float(np.max(np.abs(gpu_h - cpu_h)))
            assert max_err < 0.08, (b, max_err)
    finally:
        pygame.quit()


@pytest.mark.parametrize('size', [(640, 480), (800, 600), (1280, 800), (1920, 1200)])
def test_selector_fits_and_operates_all_biomes_and_weathers(size):
    pygame.font.init()
    pygame.display.init()
    ui = FieldUI(ROOT)
    c = WinterWeatherCycle(0)
    ui.open = True
    ui.layout(size, c, DEFAULTS, None, 0)
    assert len(ui.items) == 4 + 6 + 1
    assert pygame.Rect((0, 0), size).contains(ui.panel)
    for item in ui.items:
        pt = (ui.panel.x + item.rect.centerx, ui.panel.y + item.rect.centery)
        res = ui.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pt), size, c, DEFAULTS, None, 0)
        if item.kind == 'biome':
            expected = ('biome', item.value)
        elif item.kind == 'toggle':
            expected = ('setting', (item.key, not bool(item.value)))
        else:
            expected = ('state', item.value)
        assert res == expected
    surf, rect = ui.draw(size, c, DEFAULTS, None, 'Photograph saved.', 2)
    assert surf.get_size() == rect.size
    prefs_on = dict(DEFAULTS, monsters=True)
    surf_on, rect_on = ui.draw(size, c, prefs_on, None, '', 0)
    assert surf_on.get_size() == rect_on.size


def test_monsters_toggle_defaults_off_and_preserves_red_tree_atmosphere():
    import preferences
    from biomes import red_tree_world_pos
    from unease import UneaseDirector

    assert DEFAULTS['monsters'] is False
    assert preferences.sanitize({'monsters': True})['monsters'] is True
    assert preferences.sanitize({'monsters': 'invalid'})['monsters'] is False

    # With monsters_enabled=False, Red Tree Dark Mode + night-only Run card still fire,
    # while peripheral shadow silhouettes and prowling creature vocalizations stay suppressed.
    u = UneaseDirector(seed=42)
    rt = red_tree_world_pos(0)
    pos = np.array([float(rt[0]) + 28.0, 1.7, float(rt[2]) - 22.0])
    look_rt = np.array([float(rt[0]), float(rt[1]) + 5.2, float(rt[2])]) - pos
    look_rt /= np.linalg.norm(look_rt)
    c_night = WinterWeatherCycle(5)
    run_cards = 0
    creatures = 0
    for _ in range(100):
        ev = u.update(0.1, pos, look_rt, 0.0, 0, c_night, daylight=0.0, monsters_enabled=False)
        if ev['run_card']:
            run_cards += 1
        if ev['creature'] is not None:
            creatures += 1
        assert u.figure_inst is None and u.figure_pos is None
    assert u.red_tree_active and u.red_tree_dark > 0.90
    assert run_cards == 1
    assert creatures == 0


def test_file_structure_has_no_empty_raw_audio_folders():
    raw_dir = ROOT / 'raw_audio'
    assert raw_dir.is_dir()
    empty_dirs = [d.name for d in raw_dir.iterdir() if d.is_dir() and not any(d.iterdir())]
    assert not empty_dirs, f'Found empty raw_audio folders: {empty_dirs}'
    assert not (ROOT / 'Snow-error.log').exists()
    assert not (ROOT.parent / 'TEMP').exists(), 'TEMP folder should be removed!'


def test_ui_contrast_and_organized_full_range_audio_assets():
    def lum(color):
        x = np.array(color) / 255.0
        x = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
        return float(x @ np.array([0.2126, 0.7152, 0.0722]))

    for bg in (GROUND, SELECTED):
        assert (lum(MUTED) + 0.05) / (lum(bg) + 0.05) >= 4.5

    expected_wavs = [
        AMB_DIR / 'pines_mono.wav', AMB_DIR / 'air_mono.wav', AMB_DIR / 'powder_mono.wav',
        AMB_DIR / 'gust_sweep.wav', AMB_DIR / 'storm_howl.wav', AMB_DIR / 'window_wind.wav',
        AMB_DIR / 'rain.wav', AMB_DIR / 'rain_roof.wav', AMB_DIR / 'rain_hood.wav',
        AMB_DIR / 'rain_horror.wav', AMB_DIR / 'aurora_mono.wav', AMB_DIR / 'aurora_hollow.wav',
        AMB_DIR / 'rain_far.wav', AMB_DIR / 'rain_reflect.wav',
        FOLEY_DIR / 'ice_crack0.wav', FOLEY_DIR / 'squeak00.wav', FOLEY_DIR / 'icestep00.wav',
        FOLEY_DIR / 'woodstep00.wav', FOLEY_DIR / 'slough0.wav', FOLEY_DIR / 'droplet00.wav',
        FOLEY_DIR / 'roamer_step00.wav', FOLEY_DIR / 'dense00.wav',
        FOLEY_DIR / 'ui_hover.wav', FOLEY_DIR / 'ui_click.wav', FOLEY_DIR / 'ui_toggle.wav',
        FOLEY_DIR / 'jump_push0.wav', FOLEY_DIR / 'land_snow0.wav', FOLEY_DIR / 'land_ice0.wav',
        FOLEY_DIR / 'land_wood0.wav', FOLEY_DIR / 'breath_in0.wav', FOLEY_DIR / 'breath_out0.wav',
        FOLEY_DIR / 'breath_fast_in0.wav', FOLEY_DIR / 'breath_fast_out0.wav',
        FOLEY_DIR / 'title_boom.wav',
        HORROR_DIR / 'horror_void.wav', HORROR_DIR / 'horror_radio.wav', HORROR_DIR / 'horror_swell0.wav',
        HORROR_DIR / 'redtree_space0.wav', HORROR_DIR / 'redtree_space1.wav', HORROR_DIR / 'redtree_sub_loop.wav',
        HORROR_DIR / 'stalker_sub0.wav', HORROR_DIR / 'stalker_sub1.wav', HORROR_DIR / 'stalker_sub2.wav',
        HORROR_DIR / 'creature_chatter0.wav', HORROR_DIR / 'creature_growl.wav', HORROR_DIR / 'creature_cosmic.wav',
        HORROR_DIR / 'creature_mumble0.wav', HORROR_DIR / 'creature_mumble_rev0.wav',
        HORROR_DIR / 'run_boom.wav', HORROR_DIR / 'run_voice.wav',
        VOICES_DIR / 'sarah_oh_shit.wav', VOICES_DIR / 'sarah_fuck.wav', VOICES_DIR / 'sarah_what.wav',
        VOICES_DIR / 'sarah_kidding.wav', VOICES_DIR / 'sarah_what_is_that.wav',
        VOICES_DIR / 'sarah_red_tree.wav', VOICES_DIR / 'sarah_what_soft.wav',
        VOICES_DIR / 'sarah_sees_me.wav', VOICES_DIR / 'sarah_get_away.wav', VOICES_DIR / 'sarah_im_fucked.wav',
    ]
    # Unused legacy stereo winds removed in favor of real Freesound recordings
    assert not (AMB_DIR / 'air.wav').exists() and not (AMB_DIR / 'powder.wav').exists()
    for wp in expected_wavs:
        assert wp.exists(), f'Missing audio asset: {wp}'
        with wave.open(str(wp), 'rb') as f:
            assert f.getframerate() == 44100 and f.getnchannels() in (1, 2)
            a = np.frombuffer(f.readframes(f.getnframes()), dtype='<i2').astype(float) / 32768.0
            assert float(np.max(np.abs(a))) < 0.97
            assert abs(float(a.mean())) < 0.002

    # Verify high-resolution Deadlock Pocket-style Taiga & Run wordmarks (>= 1400 px wide!)
    from PIL import Image
    for tname in ('taiga_title.png', 'run_title.png'):
        tp = TEX_DIR / tname
        assert tp.exists()
        im = Image.open(tp)
        assert im.mode == 'RGBA'
        assert im.size[0] >= 1400 and im.size[1] >= 1000, f'{tname} too low-res: {im.size}'
        alpha = np.asarray(im)[:, :, 3]
        assert int((alpha > 200).sum()) > 120000
    assert (TEX_DIR / 'rain_sheet.png').exists()
    assert len(list(FOLEY_DIR.glob('droplet*.wav'))) == 12
    assert len(list(FOLEY_DIR.glob('roamer_step*.wav'))) == 12
    assert len(list(FOLEY_DIR.glob('ice_crack*.wav'))) == 4
    assert len(list(FOLEY_DIR.glob('slough*.wav'))) == 8
    assert len(list(FOLEY_DIR.glob('breath_fast_in*.wav'))) == 3
    assert len(list(FOLEY_DIR.glob('breath_fast_out*.wav'))) == 3
    assert len(list(HORROR_DIR.glob('horror_swell*.wav'))) == 3
    assert len(list(HORROR_DIR.glob('stalker_sub*.wav'))) == 3
    assert len(list(HORROR_DIR.glob('creature_mumble[0-9].wav'))) == 6
    assert len(list(HORROR_DIR.glob('creature_mumble_rev[0-9].wav'))) == 6
    assert len(list(VOICES_DIR.glob('sarah_*.wav'))) == 10

    # Verify WSOLA fast breathing is ~1.5x faster WITHOUT chipmunk pitch shift!
    def _centroid(p):
        with wave.open(str(p), 'rb') as wf:
            a = np.frombuffer(wf.readframes(wf.getnframes()), dtype='<i2').astype(float).reshape(-1, 2) / 32768.0
        m = a.mean(axis=1)
        sp = np.abs(np.fft.rfft(m)) ** 2
        fq = np.fft.rfftfreq(len(m), 1.0 / 44100.0)
        msk = (fq >= 120.0) & (fq <= 10000.0)
        return len(m), float((fq[msk] * sp[msk]).sum() / max(sp[msk].sum(), 1e-18))

    for kind in ('in', 'out'):
        for k in range(3):
            n1, c1 = _centroid(FOLEY_DIR / f'breath_{kind}{k}.wav')
            n2, c2 = _centroid(FOLEY_DIR / f'breath_fast_{kind}{k}.wav')
            assert 1.35 <= (n1 / n2) <= 1.75
            assert 0.85 <= (c2 / c1) <= 1.15, f'breath_fast_{kind}{k} shifted pitch like chipmunk: {c2/c1:.3f}'

    # Verify heavy Zimmer / Little Nightmares sub-bass cues (safe <26Hz cut + deep 26-85Hz chest weight!)
    for sub_name in ('run_boom.wav', 'stalker_sub0.wav', 'stalker_sub1.wav', 'stalker_sub2.wav', 'redtree_sub_loop.wav'):
        with wave.open(str(HORROR_DIR / sub_name), 'rb') as wf:
            a = np.frombuffer(wf.readframes(wf.getnframes()), dtype='<i2').astype(float).reshape(-1, 2) / 32768.0
            assert float(np.max(np.abs(a))) <= 0.85, f'{sub_name} exceeds safe peak ceiling!'
            m = a.mean(axis=1)
            sp = np.abs(np.fft.rfft(m)) ** 2
            fq = np.fft.rfftfreq(len(m), 1.0 / 44100.0)
            tot = float(sp.sum()) + 1e-18
            assert float(sp[fq < 26.0].sum()) / tot < 0.015, f'{sub_name} has unsafe infrasonic <26Hz energy!'
            assert float(sp[(fq >= 26.0) & (fq < 85.0)].sum()) / tot > 0.65, f'{sub_name} lacks deep sub-bass weight!'
    with wave.open(str(HORROR_DIR / 'run_voice.wav'), 'rb') as wf:
        assert wf.getnframes() / wf.getframerate() >= 8.0

    # Verify full-length unmodified rain_horror.wav (>= 150s stereo, full 60Hz-12kHz energy!)
    with wave.open(str(AMB_DIR / 'rain_horror.wav'), 'rb') as wf:
        assert wf.getnchannels() == 2
        dur = wf.getnframes() / wf.getframerate()
        assert dur >= 150.0
        a = np.frombuffer(wf.readframes(wf.getnframes()), dtype='<i2').astype(float).reshape(-1, 2) / 32768.0
        mono = a.mean(axis=1)
        seg = mono[:44100 * 30]
        sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
        fq = np.fft.rfftfreq(len(seg), 1.0 / 44100.0)
        sub_e = float(sp[(fq >= 25) & (fq < 120)].sum())
        mid_e = float(sp[(fq >= 250) & (fq < 2000)].sum())
        hi_e = float(sp[(fq >= 3000) & (fq < 14000)].sum())
        assert sub_e > 0.0 and mid_e > 0.0 and hi_e > 0.0
        assert hi_e / mid_e > 1e-4, 'rain_horror.wav appears low-passed!'
        assert sub_e / mid_e > 0.10, 'rain_horror.wav appears high-passed!'

    # Verify redtree_space0 & 1 are UN-ENVELOPED (flat steady temporal RMS, no pulsing bump!) & full-range
    for k in range(2):
        with wave.open(str(HORROR_DIR / f'redtree_space{k}.wav'), 'rb') as wf:
            a = np.frombuffer(wf.readframes(wf.getnframes()), dtype='<i2').astype(float).reshape(-1, 2) / 32768.0
            mono = a.mean(axis=1)
            step = 44100
            bins = [float(np.sqrt(np.mean(mono[i:i + step] ** 2))) for i in range(0, len(mono) - step + 1, step)]
            assert max(bins) / max(min(bins), 1e-6) < 1.80, f'redtree_space{k} still has pulsing envelope!'
            sp = np.abs(np.fft.rfft(mono))
            fq = np.fft.rfftfreq(len(mono), 1.0 / 44100.0)
            hi = float(np.mean(sp[(fq >= 3000) & (fq <= 12000)]))
            lo = float(np.mean(sp[(fq >= 100) & (fq <= 1000)]))
            assert hi > lo * 0.03, f'redtree_space{k} looks muffled!'

    # Verify backward mumble is genuinely time-reversed with reverse-reverb pre-echo tail!
    with wave.open(str(HORROR_DIR / 'creature_mumble0.wav'), 'rb') as wf1, wave.open(str(HORROR_DIR / 'creature_mumble_rev0.wav'), 'rb') as wf2:
        a1 = np.frombuffer(wf1.readframes(wf1.getnframes()), dtype='<i2').astype(float)
        a2 = np.frombuffer(wf2.readframes(wf2.getnframes()), dtype='<i2').astype(float)
        assert len(a2) > len(a1)
        rev_back = a2[::-1][:len(a1)]
        corr_rev = float(np.corrcoef(a1, rev_back)[0, 1])
        corr_fwd = abs(float(np.corrcoef(a1, a2[:len(a1)])[0, 1]))
        assert corr_rev > 0.30 and corr_rev > corr_fwd * 3.0, f'Reversed mumble check failed: rev={corr_rev:.3f} fwd={corr_fwd:.3f}'
    assert len(list(HORROR_DIR.glob('monster_breath_loop[0-9].wav'))) == 4
    assert (HORROR_DIR / 'teeth_chatter_loop.wav').exists()


def test_15_bone_character_rigs_have_zero_arm_torso_intersection():
    for cname, arch in (
        ('player_goth', 'player'),
        ('roam_killer1', 'killer'),
        ('roam_killer2', 'killer'),
        ('roam_killer3', 'killer'),
        ('roam_killer4', 'killer'),
        ('roam_monster', 'monster'),
        ('roam_monster2', 'monster'),
        ('roam_monster3', 'monster'),
    ):
        npz_p = CHAR_DIR / f'{cname}.npz'
        assert npz_p.exists() and (CHAR_DIR / f'{cname}.png').exists()
        z = np.load(npz_p)
        v = z['verts']
        assert v.shape[1] == 16
        assert z['joints'].shape == (15, 3)
        rig = CharacterRig(z['joints'], z['parents'], float(z['rest_arm_rad']), float(z['torso_half_w']), float(z['height']))
        pos = v[:, :3]
        bi = np.round(v[:, 8:12]).astype(int)
        bw = v[:, 12:16]
        is_l_fore = np.array([bw[i, (bi[i] == B_L_FARM)].sum() > 0.6 for i in range(len(v))])
        is_r_fore = np.array([bw[i, (bi[i] == B_R_FARM)].sum() > 0.6 for i in range(len(v))])
        is_torso = np.array([bw[i, np.isin(bi[i], [B_HIPS, B_SPINE, B_CHEST])].sum() > 0.7 for i in range(len(v))])
        assert is_l_fore.any() and is_r_fore.any() and is_torso.any()
        for phase in np.linspace(0.0, math.tau, 8, endpoint=False):
            for amp, spr in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0)):
                M = rig.compute_skin_matrices(phase, amp, 1.0, archetype=arch, sprint=spr)
                skinned = np.zeros_like(pos)
                for i in range(len(v)):
                    S = sum(bw[i, k] * M[bi[i, k]] for k in range(4))
                    skinned[i] = (S[:3, :3] @ pos[i]) + S[:3, 3]
                tp = skinned[is_torso]
                lf = skinned[is_l_fore]
                rf = skinned[is_r_fore]
                y_lo = min(lf[:, 1].min(), rf[:, 1].min()) - 0.02
                y_hi = max(lf[:, 1].max(), rf[:, 1].max()) + 0.02
                tp_band = tp[(tp[:, 1] >= y_lo) & (tp[:, 1] <= y_hi)]
                tx_min, tx_max = float(tp_band[:, 0].min()), float(tp_band[:, 0].max())
                tz_min, tz_max = float(tp_band[:, 2].min()), float(tp_band[:, 2].max())
                ov_l = int(((lf[:, 0] > tx_min + 0.005) & (lf[:, 2] > tz_min) & (lf[:, 2] < tz_max)).sum())
                ov_r = int(((rf[:, 0] < tx_max - 0.005) & (rf[:, 2] > tz_min) & (rf[:, 2] < tz_max)).sum())
                assert ov_l + ov_r == 0, f'{cname} arm intersects torso ({ov_l+ov_r} verts)!'
        if cname == 'player_goth':
            # Intact shoulders/collar safely below eye camera at 1.68 m!
            assert 1.38 < float(pos[:, 1].max()) < 1.54

    # Verify the unique 15-bone towering Scissor creature rig & animated shearing blades!
    sc_p = CHAR_DIR / 'roam_scissors.npz'
    assert sc_p.exists() and (CHAR_DIR / 'roam_scissors.png').exists()
    zs = np.load(sc_p)
    assert str(zs['rig_kind']) == 'scissors'
    assert zs['joints'].shape == (15, 3)
    assert all(int(zs['parents'][i]) < i for i in range(15))
    srig = CharacterRig(
        zs['joints'], zs['parents'], float(zs['rest_arm_rad']), float(zs['torso_half_w']), float(zs['height']),
        rig_kind='scissors', shear_axis=zs['shear_axis'],
    )
    m_open = srig.compute_skin_matrices(0.5, 1.0, 0.60, archetype='scissors')
    m_shut = srig.compute_skin_matrices(2.1, 1.0, 0.85, archetype='scissors')
    assert np.isfinite(m_open).all() and np.isfinite(m_shut).all()
    # Moving scissor blade (bone 10) must genuinely articulate between open and snapped-shut frames!
    assert float(np.linalg.norm(m_open[10] - m_shut[10])) > 0.15


def test_unease_dark_mode_run_card_and_roamer_convergence():
    from biomes import red_tree_world_pos
    from meshes import (
        build_fallen_log_mesh, build_birch_snag_mesh, build_spire_rock_mesh,
        build_dock_mesh, build_rowboat_mesh, build_red_tree_mesh,
        build_figure_mesh, build_monolith_mesh,
    )
    from unease import UneaseDirector
    from roamers import RoamerDirector

    for fn in (
        build_fallen_log_mesh, build_birch_snag_mesh, build_spire_rock_mesh,
        build_dock_mesh, build_rowboat_mesh, build_red_tree_mesh,
        build_figure_mesh, build_monolith_mesh,
    ):
        v, idx = fn()
        assert len(v) > 8 and len(idx) > 8 and np.isfinite(v).all()

    sc = BiomeScatter()
    for b in range(len(BIOME_LABELS)):
        assert 'post' not in sc.data[b] and 'cairn' not in sc.data[b]
        assert len(sc.data[b]['red_tree']) == 1

    # 0. Verify Red Tree is placed further away from spawn (>= 65 m in all 4 biomes!)
    from biomes import spawn_view
    for b in range(len(BIOME_LABELS)):
        sx, sz, _, _ = spawn_view(b)
        rt_b = red_tree_world_pos(b)
        assert math.hypot(float(rt_b[0]) - sx, float(rt_b[2]) - sz) >= 65.0, f'Red Tree too close to spawn in biome {b}'

    # 1. DAYTIME Red Tree stare: locks darkness ON, triggers creature events, NEVER fires night-only 'Run' card,
    #    and stays PERSISTENT even when looking away (only ending beyond 180 m from the Red Tree)!
    u_day = UneaseDirector(seed=42)
    rt = red_tree_world_pos(0)
    pos = np.array([float(rt[0]) + 28.0, 1.7, float(rt[2]) - 22.0])
    look_rt = np.array([float(rt[0]), float(rt[1]) + 5.2, float(rt[2])]) - pos
    look_rt /= np.linalg.norm(look_rt)
    c_day = WinterWeatherCycle(0)
    day_run_cards = 0
    day_locks = 0
    got_creature = False
    for _ in range(85):
        ev = u_day.update(0.1, pos, look_rt, 0.0, 0, c_day, daylight=1.0)
        if ev['run_card']:
            day_run_cards += 1
        if ev['red_mode_locked']:
            day_locks += 1
            assert not ev['is_aurora_night']
        if ev['creature'] is not None:
            got_creature = True
    assert u_day.red_tree_active and u_day.red_tree_dark > 0.90 and got_creature and day_locks == 1
    assert day_run_cards == 0, 'Run card must NOT trigger during daytime!'
    # Looking away for 20s must NOT end Dark Mode!
    look_away = -look_rt
    for _ in range(200):
        u_day.update(0.1, pos, look_away, 0.0, 0, c_day, daylight=1.0)
    assert u_day.red_tree_active and u_day.red_tree_dark > 0.95, 'Dark Mode must stay persistent when looking away!'
    # Sprinting far away (>180 m from Red Tree) clears Dark Mode
    far_pos = np.array([float(rt[0]) + 195.0, 1.7, float(rt[2])], dtype=float)
    u_day.update(0.1, far_pos, look_away, 6.0, 0, c_day, daylight=1.0)
    assert not u_day.red_tree_active, 'Dark Mode should clear after escaping >180 m from the Red Tree!'

    # 1b. Red Tree mind-games: occasional subtle tremor AND gaslighting ground-sink -> returns on turn-away!
    u_trick = UneaseDirector(seed=7)
    u_trick.age = 20.0
    u_trick.next_red_sink = 0.0
    u_trick.next_red_shake = 0.0
    u_trick.red_tree_sink_state = 'sinking'
    for _ in range(30):
        u_trick.update(0.1, pos, look_rt, 0.0, 0, c_day, daylight=1.0)
    assert u_trick.red_tree_sink_state == 'hidden' and u_trick.red_tree_sink >= 0.99
    # Turning completely away silently pops the Red Tree straight back up!
    u_trick.update(0.1, pos, look_away, 0.0, 0, c_day, daylight=1.0)
    assert u_trick.red_tree_sink_state == 'up' and u_trick.red_tree_sink == 0.0

    # 2. POLAR NIGHT Red Tree stare: fires night-only 'Run' card exactly once (and flags is_aurora_night=True)!
    u_night = UneaseDirector(seed=42)
    c_night = WinterWeatherCycle(5)  # Polar night (aurora=1.0, daylight=0.0)
    night_run_cards = 0
    night_lock_aurora = False
    for _ in range(85):
        ev = u_night.update(0.1, pos, look_rt, 0.0, 0, c_night, daylight=0.0)
        if ev['red_mode_locked']:
            night_lock_aurora = bool(ev['is_aurora_night'])
        if ev['run_card']:
            night_run_cards += 1
    assert u_night.red_tree_active and night_run_cards == 1 and night_lock_aurora

    # 3. Verify fixed 4 widely spread dwellers/biome (incl. faster towering 1.32x Apex Scissor creature),
    #    ZERO Dark Mode teleporting, map-wide convergence -> agonizing slow inching + Dark Mode head-shaking!
    rd = RoamerDirector()
    for b in range(len(BIOME_LABELS)):
        rd.reset_biome(b, scatter=sc)
        assert len(rd.roamers) == 4
        sc_list = [r for r in rd.roamers if r.archetype == 'scissors']
        others = [r for r in rd.roamers if r.archetype != 'scissors']
        assert len(sc_list) == 1 and sc_list[0].scale >= 1.30
        assert sc_list[0].speed > max(r.speed for r in others), 'Scissor creature must be faster than others!'
        sx, sz, _, _ = spawn_view(b)
        assert all(math.hypot(float(r.pos[0]) - sx, float(r.pos[2]) - sz) >= 55.0 for r in rd.roamers), (
            f'Roamers too crowded near spawn in biome {b}'
        )
    rd.reset_biome(0, scatter=sc)
    pos_spawn = np.array([0.0, 1.7, -18.0])
    gfn = lambda x, z: walkable_height(x, z, 0)
    before_pos = [r.pos.copy() for r in rd.roamers]
    rd.update(0.1, pos_spawn, 0, gfn, scatter=sc, dark_mode=True, player_yaw=0.0)
    for r, bp in zip(rd.roamers, before_pos):
        step_jump = math.hypot(float(r.pos[0] - bp[0]), float(r.pos[2] - bp[2]))
        assert step_jump < 1.0, f'Dark Mode teleported {r.model_key} by {step_jump:.1f}m!'
    # Sustained map-wide convergence from wide spread (up to 180m) + agonizing slow inching + Silent Hill head-shake!
    max_head_shake = 0.0
    for _ in range(560):  # 56s of sustained Dark Mode
        rd.update(0.1, pos_spawn, 0, gfn, scatter=sc, dark_mode=True, player_yaw=0.0)
        max_head_shake = max(max_head_shake, max(r.head_shake for r in rd.roamers))
    dists = [math.hypot(float(r.pos[0] - pos_spawn[0]), float(r.pos[2] - pos_spawn[2])) for r in rd.roamers]
    assert all(1.55 <= d <= 6.2 for d in dists), f'Dark-mode roamers did not converge/inch cleanly: {dists}'
    assert all(r.staring > 0.75 and r.walk_amp < 0.30 for r in rd.roamers)
    assert max_head_shake > 0.45, 'Expected Silent Hill violent head-shake bursts in Dark Mode!'
    # Verify continued relentless slow inching over 25 more seconds (never clipping camera < 1.55m!)
    mean_d_before = sum(dists) / len(dists)
    for _ in range(250):
        rd.update(0.1, pos_spawn, 0, gfn, scatter=sc, dark_mode=True, player_yaw=0.0)
    dists_after = [math.hypot(float(r.pos[0] - pos_spawn[0]), float(r.pos[2] - pos_spawn[2])) for r in rd.roamers]
    assert sum(dists_after) / len(dists_after) < mean_d_before, 'Creatures should keep slowly inching inward!'
    assert all(d >= 1.55 for d in dists_after), f'Creature clipped player personal space: {dists_after}'


def test_ctrl_minimizes_panel_to_compact_corner_pill():
    pygame.font.init()
    pygame.display.init()
    ui = FieldUI(ROOT)
    c = WinterWeatherCycle(0)
    # Minimalist HUD starts collapsed as sleek translucent corner pill
    assert ui.collapsed and not ui.open
    surf, rect = ui.draw((640, 480), c, DEFAULTS, None, '', 1)
    assert rect.height < 48 and pygame.Rect((0, 0), (640, 480)).contains(rect)
    assert surf.get_size() == rect.size
    # Ctrl expands panel, second Ctrl collapses back to corner pill
    ui.toggle_minimize()
    assert not ui.collapsed and not ui.open
    surf_exp, rect_exp = ui.draw((640, 480), c, DEFAULTS, None, '', 1)
    assert rect_exp.height > 300 and pygame.Rect((0, 0), (640, 480)).contains(rect_exp)
    assert surf_exp.get_size() == rect_exp.size
    ui.toggle_minimize()
    assert ui.collapsed and not ui.open


def test_openal_soft_spatial_initializes_and_plays_redtree_and_rain_horror():
    from soundscape import WinterSoundscape
    ss = WinterSoundscape(ROOT, silent=False)
    assert ss.al.enabled and not ss.al.hrtf_active if hasattr(ss.al, 'hrtf_active') else ss.al.enabled
    assert len(ss.al_redtree) == 2
    assert ss.al_rain_horror is not None
    assert len(ss.al_creature_mumble) == 6
    assert len(ss.al_creature_mumble_rev) == 6
    assert len(ss.al_roamer_srcs) == 8
    assert len(ss.al_breath_in) == 3 and len(ss.al_breath_out) == 3
    assert len(ss.al_breath_fast_in) == 3 and len(ss.al_breath_fast_out) == 3
    assert ss.al_run_boom_src is not None and ss.al_run_voice_src is not None
    assert ss.al_storm_howl is not None and ss.al_window_wind is not None and ss.al_rain_hood is not None
    assert ss.al_redtree_sub is not None and len(ss.al_stalker_sub) == 3
    assert ss.al_lake_red_bed is not None and ss.al_redmode_growl_src is not None
    assert len(ss.al_monster_breath_loops) == 4 and len(ss.al_roamer_breath_srcs) == 8
    assert ss.al_scissor_chatter_loop is not None
    assert len(ss.al_scissor_shear) == 5 and len(ss.al_teeth_chatter) == 5
    assert ss.al_hearth_fire is not None
    assert len(ss.al_frost_crack) == 6 and len(ss.al_cabin_creak) == 4
    assert len(ss.al_ice_sing) == 4 and len(ss.al_ice_boom) == 3
    assert len(ss.al_roamer_steps) == 12
    assert len(ss.al_sarah_bufs) == 10
    basis = np.eye(3, dtype='f4')
    # Boreal Taiga Red Mode: space track + sub-bass play, Frozen Lake eerie bed stays silent
    ss.update(
        0.05, 5.0, np.array([0.0, 1.7, 0.0]), basis, (0.0, 0.0), 0.0, 0, 0.2, (1.0, 0.0),
        1.0, 0.0, 0.0, 0.75, 0.8, 0.3, 0.8, True, False,
        red_tree_dark=0.95, red_tree_track=1, red_tree_near=1.0, red_tree_stare=1.0,
    )
    assert ss.redtree_active_idx == 1
    assert ss.al_redtree[1].is_playing() and not ss.al_redtree[0].is_playing()
    assert ss.al_redtree_sub.is_playing()
    assert not ss.al_lake_red_bed.is_playing()
    assert ss.al_rain_horror.is_playing()
    # Frozen Lake Red Mode: eerie ambient lake bed engages!
    ss.update(
        0.05, 5.1, np.array([0.0, 0.2, -200.0]), basis, (0.0, 0.0), 0.0, 1, 0.2, (1.0, 0.0),
        0.0, 0.0, 0.0, 0.75, 0.8, 0.3, 0.8, True, False,
        red_tree_dark=0.95, red_tree_track=1, red_tree_near=1.0, red_tree_stare=1.0,
    )
    assert ss.al_lake_red_bed.is_playing()
    ss.close()


def test_stalker_ai_peeking_gaze_freeze_backwalk_and_multishade_red_tree():
    from meshes import build_red_tree_mesh
    from roamers import RoamerDirector

    # 1. Multi-shade Red Tree must have wide crimson/oxblood luminance contrast (NOT one flat red!)
    rv, _ = build_red_tree_mesh()
    foliage = rv[rv[:, 8] > 4.5]
    assert len(foliage) > 50
    red_vals = foliage[:, 9]
    assert float(red_vals.min()) < 0.14, f'Red Tree lacks dark oxblood shadows: min_r={red_vals.min():.3f}'
    assert float(red_vals.max()) > 0.45, f'Red Tree lacks rich crimson tips: max_r={red_vals.max():.3f}'
    assert float(np.std(red_vals)) > 0.10, f'Red Tree red channel looks too flat: std={np.std(red_vals):.3f}'

    # 2. Pre-Red-Tree Stalker AI: dynamic trail/peek assignment, gaze-freeze eye-contact event,
    #    3D footsteps, reverse-walk mind-games, and ZERO teleporting!
    sc = BiomeScatter()
    rd = RoamerDirector(seed=12345)
    rd.reset_biome(0, scatter=sc)
    pos = np.array([0.0, walkable_height(0.0, -18.0, 0) + 1.68, -18.0], dtype=float)
    fwd = np.array([0.0, 0.0, 1.0], dtype=float)
    gfn = lambda x, z: walkable_height(x, z, 0)

    # Walk gently forward for 22s so 1-3 roamers promote to stalking, emit 3D footsteps & scissor shears,
    # and keep head_shake strictly 0.0 outside Dark Mode!
    steps_seen = 0
    shears_seen = 0
    for step_i in range(220):
        prev = [r.pos.copy() for r in rd.roamers]
        pos[2] += 0.12
        pos[1] = gfn(pos[0], pos[2]) + 1.68
        rd.update(0.1, pos, 0, gfn, scatter=sc, dark_mode=False, player_yaw=0.0, player_forward=fwd, player_speed=1.2, weather_cover=0.8)
        for r, p0 in zip(rd.roamers, prev):
            assert math.hypot(float(r.pos[0] - p0[0]), float(r.pos[2] - p0[2])) < 0.8, 'Stalker teleported!'
            assert r.head_shake == 0.0, 'Head-shaking must NOT activate outside Dark Mode!'
        steps_seen += len(rd.pending_steps)
        shears_seen += len(rd.pending_shears)
        rd.pending_steps.clear()
        rd.pending_shears.clear()
        rd.pending_chatter.clear()
    stalkers = [r for r in rd.roamers if r.stalk_state != 'wander']
    assert len(stalkers) >= 1, 'Expected at least 1 dweller to enter stalking behavior!'
    assert steps_seen > 0, 'Expected stride-synced 3D stalker footsteps!'
    assert shears_seen > 0, 'Expected blade-synced 3D Scissor shear snap events!'

    # Turn camera straight onto a nearby peeking creature -> must enter gaze_freeze or retract_cover & emit eye_contact_event!
    st = stalkers[0]
    st.pos[0] = pos[0] + 16.0
    st.pos[2] = pos[2] + 4.0
    st.pos[1] = gfn(st.pos[0], st.pos[2])
    st.stalk_state = 'peek_cover'
    st.stalk_timer = 8.0
    st.caught_timer = 0.0
    st.eye_lock_notified = False
    look_st = np.array([st.pos[0] - pos[0], 0.0, st.pos[2] - pos[2]], dtype=float)
    look_st /= np.linalg.norm(look_st)
    got_eye_lock = False
    for _ in range(10):
        rd.update(0.05, pos, 0, gfn, scatter=sc, dark_mode=False, player_forward=look_st, player_speed=0.0)
        if rd.eye_contact_event is not None:
            got_eye_lock = True
    assert got_eye_lock and st.stalk_state in ('gaze_freeze', 'retract_cover') and st.staring > 0.35

    # Verify backwalk actually decrements walk_phase while staring directly at player!
    st.stalk_state = 'backwalk'
    st.reverse_walk = True
    st.stalk_timer = 4.0
    phase_before = st.walk_phase
    for _ in range(12):
        rd.update(0.1, pos, 0, gfn, scatter=sc, dark_mode=False, player_forward=look_st, player_speed=0.0)
    assert st.walk_phase < phase_before, 'Backwalk must run gait phase in reverse!'


def test_postmix_cold_rain_and_dark_mode_headroom_no_clipping():
    """Worst-case offline post-mix bus check: Cold Rain AND chaotic Dark Mode Lake chorus + Sarah shout + 808 sub < 0 dBFS."""
    from soundscape import OUTPUT_GAIN

    def load_stereo(path):
        with wave.open(str(path), 'rb') as wf:
            ch = wf.getnchannels()
            a = np.frombuffer(wf.readframes(wf.getnframes()), dtype='<i2').astype(np.float64) / 32768.0
            a = a.reshape(-1, ch)
            return a if ch == 2 else np.column_stack([a[:, 0], a[:, 0]])

    N = 44100 * 3
    def take(path, gain):
        a = load_stereo(path)
        if len(a) < N:
            reps = (N // len(a)) + 2
            a = np.tile(a, (reps, 1))
        return a[:N] * gain

    # 1. Worst-case active Cold Rain outdoors + Sarah shout + vocal-ducked 808 sub-drop simultaneously
    voice_duck = 1.0 - 0.34
    sub_duck = 1.0 - 0.32
    low_d = voice_duck * sub_duck
    mix = (
        take(AMB_DIR / 'rain_horror.wav', 0.78 * low_d)
        + take(AMB_DIR / 'rain.wav', 0.56 * voice_duck)
        + take(AMB_DIR / 'rain_hood.wav', 0.30 * voice_duck)
        + take(AMB_DIR / 'rain_far.wav', 0.24 * voice_duck)
        + take(AMB_DIR / 'rain_reflect.wav', 0.22 * voice_duck)
        + take(FOLEY_DIR / 'droplet04.wav', 0.48 * voice_duck)
        + take(VOICES_DIR / 'sarah_get_away.wav', 1.04)
        + take(HORROR_DIR / 'stalker_sub0.wav', 0.92 * (1.0 - 0.44))
    ) * (0.75 * OUTPUT_GAIN)
    pk = float(np.max(np.abs(mix)))
    assert pk < 0.96, f'Worst-case Cold Rain + Shout + Sub-drop bus clips: peak={pk:.3f}!'

    # 2. Worst-case chaotic Dark Mode on Frozen Lake (lake_red_bed + redtree_space + sub + 4 mumbles + 3 monster breaths + shear + Sarah!)
    vox_m = 1.0 - 0.36
    dark_mix = (
        take(HORROR_DIR / 'lake_red_bed.wav', 0.82 * (1.0 - 0.42))
        + take(HORROR_DIR / 'redtree_space0.wav', 1.04 * 0.72 * (1.0 - 0.28))
        + take(HORROR_DIR / 'redtree_sub_loop.wav', 0.68 * 0.62 * (1.0 - 0.46) * (1.0 - 0.35))
        + take(HORROR_DIR / 'creature_mumble_rev0.wav', 0.62 * vox_m * 0.50)
        + take(HORROR_DIR / 'creature_mumble_rev1.wav', 0.62 * vox_m * 0.45)
        + take(HORROR_DIR / 'creature_mumble_rev2.wav', 0.62 * vox_m * 0.45)
        + take(HORROR_DIR / 'monster_breath_loop0.wav', 0.82 * vox_m * 0.55)
        + take(HORROR_DIR / 'monster_breath_loop1.wav', 0.82 * vox_m * 0.45)
        + take(HORROR_DIR / 'scissor_shear0.wav', 0.84 * (1.0 - 0.25) * 0.55)
        + take(HORROR_DIR / 'teeth_chatter_loop.wav', 0.78 * (1.0 - 0.30) * 0.55)
        + take(VOICES_DIR / 'sarah_get_away.wav', 1.04)
        + take(HORROR_DIR / 'stalker_sub0.wav', 0.92 * (1.0 - 0.44))
    ) * (0.75 * OUTPUT_GAIN)
    pk_dark = float(np.max(np.abs(dark_mix)))
    assert pk_dark < 0.96, f'Worst-case Dark Mode Frozen Lake chaotic chorus clips: peak={pk_dark:.3f}!'


def test_foley_slicer_detects_distinct_transients():
    from import_foley import slice_footsteps, SR
    sig = np.random.default_rng(1).normal(0, 0.002, SR * 3)
    for t0 in (0.3, 1.0, 1.7, 2.4):
        s0 = int(t0 * SR)
        ln = int(0.18 * SR)
        tt = np.arange(ln) / SR
        sig[s0:s0 + ln] += np.random.default_rng(int(t0 * 100)).normal(0, 0.4, ln) * np.exp(-tt / 0.045)
    slices = slice_footsteps(sig, max_slices=8)
    assert len(slices) == 4


def test_walk_assist_and_winter_air():
    from interaction import WalkAssist
    from winter_air import WinterAir
    w = WalkAssist()
    w.toggle()
    w.check(0.1, 1.5)
    assert w.active
    w.check(0.1, 1.5, blocked=True)
    assert not w.active
    for gust in (0.0, 0.5, 1.0):
        for storm in (0.0, 1.0):
            air = WinterAir.sample(40.0, gust, storm, 1440.0)
            assert all(0.0 <= v <= 1.0 for v in (air.crystals, air.fog, air.drift))


def test_glb_animation_importer_roundtrip_and_euler_exactness(tmp_path):
    """Verify synthetic Meshy/Mixamo .glb (LINEAR + CUBICSPLINE) bakes & plays on CharacterRig,
    and analytical _euler_yxz matches Ry @ Rx @ Rz to < 1e-6."""
    import json
    import struct
    import sys as _sys
    _tools = str(ROOT / 'tools')
    if _tools not in _sys.path:
        _sys.path.insert(0, _tools)
    import import_animations as imp
    from char_anim import CharacterRig, load_baked_clips, _euler_yxz, _rot_x, _rot_y, _rot_z

    # Exactness check for fast closed-form _euler_yxz
    for rx, ry, rz in ((0.31, -0.74, 0.52), (-1.1, 0.0, 0.85), (0.0, 0.42, 0.0), (0.0, 0.0, 0.0)):
        ref = _rot_y(ry) @ _rot_x(rx) @ _rot_z(rz)
        got = _euler_yxz(rx=rx, ry=ry, rz=rz)
        assert float(np.max(np.abs(got - ref))) < 1e-6

    # Minimal valid binary .glb with 15 Mixamo bones + LINEAR & CUBICSPLINE samplers
    names = [
        'mixamorig:Hips', 'mixamorig:Spine', 'mixamorig:Spine2', 'mixamorig:Neck', 'mixamorig:Head',
        'mixamorig:LeftArm', 'mixamorig:LeftForeArm', 'mixamorig:RightArm', 'mixamorig:RightForeArm',
        'mixamorig:LeftUpLeg', 'mixamorig:LeftLeg', 'mixamorig:LeftFoot',
        'mixamorig:RightUpLeg', 'mixamorig:RightLeg', 'mixamorig:RightFoot',
    ]
    nodes = [{'name': nm, 'translation': [0.0, 0.1, 0.0], 'rotation': [0.0, 0.0, 0.0, 1.0]} for nm in names]
    times = np.array([0.0, 0.5, 1.0], dtype='<f4')
    qx = lambda a: [math.sin(a * 0.5), 0.0, 0.0, math.cos(a * 0.5)]
    leg_l = np.array([qx(0.35), qx(-0.35), qx(0.35)], dtype='<f4')
    hips_t = np.array([[0.0, 0.95, 0.0], [0.0, 0.99, 0.3], [0.0, 0.95, 0.6]], dtype='<f4')
    spine_cs = np.zeros((3, 3, 4), dtype='<f4')
    for k, a in enumerate((0.10, -0.10, 0.10)):
        spine_cs[k, 1] = qx(a)
    spine_cs = spine_cs.reshape(-1, 4)
    chunks = [times.tobytes(), leg_l.tobytes(), hips_t.tobytes(), spine_cs.tobytes()]
    offs, cur = [], 0
    for ch in chunks:
        offs.append((cur, len(ch)))
        cur += len(ch)
    blob = b''.join(chunks) + b'\x00' * ((-cur) % 4)
    gltf = {
        'asset': {'version': '2.0'},
        'nodes': nodes,
        'buffers': [{'byteLength': len(blob)}],
        'bufferViews': [{'buffer': 0, 'byteOffset': o, 'byteLength': l} for o, l in offs],
        'accessors': [
            {'bufferView': 0, 'componentType': 5126, 'count': 3, 'type': 'SCALAR'},
            {'bufferView': 1, 'componentType': 5126, 'count': 3, 'type': 'VEC4'},
            {'bufferView': 2, 'componentType': 5126, 'count': 3, 'type': 'VEC3'},
            {'bufferView': 3, 'componentType': 5126, 'count': 9, 'type': 'VEC4'},
        ],
        'animations': [{
            'name': 'Walk',
            'samplers': [
                {'input': 0, 'output': 1, 'interpolation': 'LINEAR'},
                {'input': 0, 'output': 2, 'interpolation': 'LINEAR'},
                {'input': 0, 'output': 3, 'interpolation': 'CUBICSPLINE'},
            ],
            'channels': [
                {'sampler': 0, 'target': {'node': 9, 'path': 'rotation'}},
                {'sampler': 1, 'target': {'node': 0, 'path': 'translation'}},
                {'sampler': 2, 'target': {'node': 1, 'path': 'rotation'}},
            ],
        }],
    }
    jb = json.dumps(gltf).encode('utf-8')
    jb += b' ' * ((-len(jb)) % 4)
    total = 12 + 8 + len(jb) + 8 + len(blob)
    glb = (
        struct.pack('<4sII', b'glTF', 2, total)
        + struct.pack('<I4s', len(jb), b'JSON') + jb
        + struct.pack('<I4s', len(blob), b'BIN\x00') + blob
    )
    glb_p = tmp_path / 'monster_walk.glb'
    out_p = tmp_path / 'anims' / 'monster_walk.npz'
    glb_p.write_bytes(glb)
    info = imp.bake_glb_animation(glb_p, out_p, fps=30)
    assert info['frames'] == 30 and info['bones_mapped'] == 2
    clips = load_baked_clips(out_p.parent)
    assert 'monster_walk' in clips
    z = np.load(ROOT / 'assets' / 'chars' / 'roam_monster.npz')
    rig = CharacterRig(z['joints'], z['parents'], float(z['rest_arm_rad']), float(z['torso_half_w']), float(z['height']), clips=clips)
    mats = rig.compute_skin_matrices(1.4, 1.0, 2.5, archetype='monster', head_shake=0.5, peek_lean=0.3)
    assert mats.shape == (16, 4, 4) and np.isfinite(mats).all()


def test_frozen_lake_dark_mode_ice_convergence_and_biome_model_variety():
    """All 4 dwellers walk cleanly onto Frozen Lake ice in Dark Mode, and all 8 baked models appear across the 4 biomes."""
    from roamers import RoamerDirector

    sc = BiomeScatter()
    rd = RoamerDirector(seed=777)
    seen_models = set()
    for b in range(4):
        rd.reset_biome(b, scatter=sc)
        assert len(rd.roamers) == 4
        assert sum(1 for r in rd.roamers if r.archetype == 'scissors') == 1
        seen_models.update(r.model_key for r in rd.roamers)
    expected_all = {
        'roam_killer1', 'roam_killer2', 'roam_killer3', 'roam_killer4',
        'roam_monster', 'roam_monster2', 'roam_monster3', 'roam_scissors',
    }
    assert seen_models == expected_all, f'Unused baked models: {expected_all - seen_models}'

    # Frozen Lake center Dark Mode convergence across black ice
    rd.reset_biome(1, scatter=sc)
    center = np.array([0.0, LAKE_LEVEL + 1.68, 0.0], dtype=float)
    fwd = np.array([0.0, 0.0, 1.0], dtype=float)
    gfn = lambda x, z: max(LAKE_LEVEL, float(biome_macro_height(x, z, 1)))
    for _ in range(4500):
        rd.update(1.0 / 60.0, center, 1, gfn, scatter=sc, dark_mode=True, player_forward=fwd)
    for r in rd.roamers:
        assert math.hypot(float(r.pos[0]), float(r.pos[2])) < 4.5
        assert abs(float(r.pos[1]) - LAKE_LEVEL) < 0.2
        assert np.isfinite(r.pos).all()


def test_glsl_no_negative_base_pow_and_star_map_png():
    """Guard against GLSL undefined pow(signed, 2.0) NaN bugs and verify lossless star-map.png."""
    import re
    import pygame
    sh_dir = ROOT / 'shaders'
    bad = []
    pat = re.compile(r'\bpow\s*\(([^,]+),\s*2\.0?\s*\)')
    for p in sorted(sh_dir.iterdir()):
        if p.suffix in ('.glsl', '.vert', '.frag'):
            for ln, line in enumerate(p.read_text(encoding='utf-8').splitlines(), 1):
                code = line.split('//')[0]
                if pat.search(code):
                    bad.append(f'{p.name}:{ln}: {code.strip()}')
    assert not bad, f'Unsafe pow(..., 2.0) in GLSL (use squaring instead): {bad}'

    spng = ROOT / 'assets' / 'textures' / 'star-map.png'
    assert spng.exists() and not (ROOT / 'assets' / 'textures' / 'star-map.npy').exists()
    img = pygame.image.load(str(spng))
    assert img.get_size() == (4096, 2048)


def test_openal_roamer_loops_mute_pause_and_reset_lifecycle():
    """Verify continuous 3D monster breathing + Scissor teeth-chatter loops mute, pause, and reset cleanly."""
    from soundscape import WinterSoundscape
    from roamers import RoamerDirector

    ss = WinterSoundscape(ROOT, silent=False)
    if not ss.al.enabled:
        return
    sc = BiomeScatter()
    rd = RoamerDirector(seed=99)
    rd.reset_biome(0, scatter=sc)
    p0 = np.array([0.0, 2.0, 0.0], dtype=float)
    for i, rm in enumerate(rd.roamers):
        rm.pos[0] = 6.0 * math.cos(i * 1.57)
        rm.pos[2] = 6.0 * math.sin(i * 1.57)
    ss.update_roamers(rd.roamers, p0, dark_mode=True, active=True, muted=False)
    assert sum(1 for b in ss.al_roamer_breath_srcs if b.is_playing()) == 4
    assert ss.al_scissor_chatter_loop is not None and ss.al_scissor_chatter_loop.is_playing()
    ss.update_roamers(rd.roamers, p0, dark_mode=True, active=True, muted=True)
    assert sum(1 for b in ss.al_roamer_breath_srcs if b.is_playing()) == 0
    assert not ss.al_scissor_chatter_loop.is_playing()
    ss.update_roamers(rd.roamers, p0, dark_mode=True, active=True, muted=False)
    ss.pause(True)
    ss.pause(False)
    ss.reset_biome()
    assert sum(1 for b in ss.al_roamer_breath_srcs if b.is_playing()) == 0
    assert not ss.al_scissor_chatter_loop.is_playing()
    ss.close()
