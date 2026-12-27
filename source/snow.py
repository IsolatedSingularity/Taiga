"""SNOW / TAIGA. Hybrid-rasterized native winter walking experience. OpenGL 3.3 / SDL2."""
from __future__ import annotations
import argparse
import atexit
from collections import deque
import json
import math
import os
from pathlib import Path
import random
import sys
import time as clock
import traceback

os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'
os.environ['SDL_WINDOWS_DPI_AWARENESS'] = 'permonitorv2'
if sys.platform == 'win32':
    import ctypes
    ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))

import numpy as np
import pygame
import moderngl

from world import weather, Footprints, landscape_data
from weather import WinterWeatherCycle, WEATHER_PRESETS
from biomes import (
    BIOME_LABELS,
    biome_macro_height,
    walkable_height,
    shelter_factor,
    surface_kind,
    spawn_view,
    resolve_outpost_collision,
    lantern_world_pos,
    hearth_world_pos,
    outpost_base_y,
)
from meshes import (
    build_clipmap_mesh,
    build_ice_mesh,
    build_rain_cylinders_mesh,
    build_spruce_mesh,
    build_pine_mesh,
    build_birch_snag_mesh,
    build_rock_mesh,
    build_spire_rock_mesh,
    build_fallen_log_mesh,
    build_dock_mesh,
    build_rowboat_mesh,
    build_outpost_mesh,
    build_red_tree_mesh,
    build_figure_mesh,
    build_monolith_mesh,
    BiomeScatter,
)
from sky_control import control_rect, FieldUI
from soundscape import WinterSoundscape
from unease import UneaseDirector
from roamers import RoamerDirector
from char_anim import CharacterRig, load_baked_clips
from paths import shaders_dir, textures_dir, chars_dir
from interaction import WalkAssist
from winter_air import WinterAir
import preferences
from gpu_snow import GpuSnowParticles

ROOT = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parent))
HOME = Path(sys.executable).parent if getattr(sys, 'frozen', False) else Path(__file__).resolve().parent

CONSTANT_DITHER_STEPS = 14.0

DITHER_MODES = (
    ('Constant', CONSTANT_DITHER_STEPS),
    ('Constant', CONSTANT_DITHER_STEPS),
    ('Constant', CONSTANT_DITHER_STEPS),
    ('Constant', CONSTANT_DITHER_STEPS),
)

_SDL_LIB = None


def _set_sdl_relative_mouse(enabled: bool) -> bool:
    """Explicitly engage SDL2 relative mouse mode so 360-deg turning never stops at screen edges."""
    global _SDL_LIB
    if sys.platform != 'win32':
        return False
    try:
        if _SDL_LIB is None:
            pg_dir = Path(pygame.__file__).resolve().parent
            candidates = list(pg_dir.glob('SDL2*.dll'))
            if getattr(sys, 'frozen', False):
                candidates.extend(Path(getattr(sys, '_MEIPASS', '')).glob('SDL2*.dll'))
            for p in candidates:
                if p.is_file():
                    lib = ctypes.CDLL(str(p))
                    lib.SDL_SetRelativeMouseMode.argtypes = [ctypes.c_int]
                    lib.SDL_SetRelativeMouseMode.restype = ctypes.c_int
                    _SDL_LIB = lib
                    break
        if _SDL_LIB is not None:
            return _SDL_LIB.SDL_SetRelativeMouseMode(1 if enabled else 0) == 0
    except Exception:
        pass
    return False

MOON_DIR = np.array([0.512, 0.423, 0.748], dtype='f4')
MOON_DIR /= np.linalg.norm(MOON_DIR)


def camera_basis(yaw, pitch, roll=0.):
    forward = np.array([math.sin(yaw) * math.cos(pitch), math.sin(pitch), math.cos(yaw) * math.cos(pitch)])
    right = np.array([math.cos(yaw), 0., -math.sin(yaw)])
    up = np.cross(forward, right)
    r = right * math.cos(roll) + up * math.sin(roll)
    u = up * math.cos(roll) - right * math.sin(roll)
    return np.column_stack([r, u, forward]).astype('f4')


def camera_view_proj(pos, basis, size, near=0.15, far=3500.0, tan_half_fov=0.63):
    """Exact projection matching sky.frag / volumetric.frag / flakes.vert (default tan half-FOV Y = 0.63, +Z forward)."""
    w, h = size
    aspect = w / max(h, 1)
    thf = max(0.25, float(tan_half_fov))
    V = np.eye(4, dtype='f4')
    V[:3, :3] = basis.T
    V[:3, 3] = -(basis.T @ np.asarray(pos, dtype='f4'))
    fx = 1.0 / (thf * aspect)
    fy = 1.0 / thf
    A = (far + near) / (far - near)
    B = -2.0 * near * far / (far - near)
    P = np.array([
        [fx, 0., 0., 0.],
        [0., fy, 0., 0.],
        [0., 0., A, B],
        [0., 0., 1., 0.],
    ], dtype='f4')
    return (P @ V).astype('f4')


def light_view_proj(cam_pos, key_dir, radius=135.0, shadow_res=1024):
    """Texel-snapped orthographic directional shadow matrix centered around camera."""
    ldir = np.asarray(key_dir, dtype='f4').copy()
    if ldir[1] < 0.20:
        ldir[1] = 0.20
    ldir /= max(float(np.linalg.norm(ldir)), 1e-5)
    # Light looks from +ldir toward scene along -ldir
    fwd = -ldir
    world_up = np.array([0., 1., 0.], dtype='f4')
    right = np.cross(world_up, fwd)
    rn = float(np.linalg.norm(right))
    right = right / rn if rn > 1e-5 else np.array([1., 0., 0.], dtype='f4')
    up = np.cross(fwd, right)

    # Snap focus center in light space to shadow-map texel size to eliminate shadow swimming
    texel = (2.0 * radius) / shadow_res
    c = np.asarray(cam_pos, dtype='f4')
    lx = math.floor(float(np.dot(c, right)) / texel) * texel
    ly = math.floor(float(np.dot(c, up)) / texel) * texel
    lz = float(np.dot(c, fwd))
    snapped = right * lx + up * ly + fwd * lz

    V = np.eye(4, dtype='f4')
    V[0, :3] = right
    V[1, :3] = up
    V[2, :3] = fwd
    V[:3, 3] = -(V[:3, :3] @ snapped)

    z_span = 260.0
    P = np.array([
        [1.0 / radius, 0., 0., 0.],
        [0., 1.0 / radius, 0., 0.],
        [0., 0., 1.0 / z_span, 0.],
        [0., 0., 0., 1.],
    ], dtype='f4')
    return (P @ V).astype('f4')


def snow_softness(x, z):
    # Coherent patches: several softer footfalls together, not random volume changes.
    return .5 + .32 * math.sin(x * .23 + z * .18) + .14 * math.sin(z * .43 - x * .31)


# Must match the #defines in shaders/rain.vert and shaders/rain_splash.vert.
RAIN_EAVE_START = 3000
RAIN_SPLASH_COUNT = 2000


def _load_shader(name: str) -> str:
    sdir = shaders_dir(ROOT)
    text = (sdir / name).read_text(encoding='utf-8-sig')
    for inc in ('terrain.glsl', 'biome_terrain.glsl', 'sky_common.glsl'):
        token = f'#include "{inc}"'
        if token in text:
            text = text.replace(token, (sdir / inc).read_text(encoding='utf-8-sig'))
    return text


class Renderer:
    """Hybrid hardware-rasterized winter renderer locked to crisp integer retro pixel grids."""

    def __init__(self, size, scale=1.0):
        self.ctx = moderngl.create_context(require=330)
        self.size = size
        self.scale = scale
        self.pixel_size = 2
        self.dither_level = 2
        self.exposure = 1.0
        self.biome_id = 0
        self.rain = 0.0

        # Fullscreen triangle buffer
        self.quad_tri = self.ctx.buffer(np.array([-1, -1, 3, -1, -1, 3], dtype='f4').tobytes())
        sdir = shaders_dir(ROOT)
        tdir = textures_dir(ROOT)
        vs = (sdir / 'scene.vert').read_text(encoding='utf-8-sig')
        sky_vs = (sdir / 'sky.vert').read_text(encoding='utf-8-sig')

        # Programs
        self.sky_prog = self.ctx.program(vertex_shader=sky_vs, fragment_shader=_load_shader('sky.frag'))
        self.terrain_prog = self.ctx.program(vertex_shader=_load_shader('terrain_mesh.vert'), fragment_shader=_load_shader('terrain_mesh.frag'))
        self.ice_prog = self.ctx.program(vertex_shader=_load_shader('ice.vert'), fragment_shader=_load_shader('ice.frag'))
        self.props_prog = self.ctx.program(vertex_shader=_load_shader('props.vert'), fragment_shader=_load_shader('props.frag'))
        self.chars_prog = self.ctx.program(vertex_shader=_load_shader('chars.vert'), fragment_shader=_load_shader('chars.frag'))
        self.shadow_prog = self.ctx.program(vertex_shader=_load_shader('shadow.vert'), fragment_shader=_load_shader('shadow.frag'))
        self.vol_prog = self.ctx.program(vertex_shader=vs, fragment_shader=_load_shader('volumetric.frag'))
        self.screen = self.ctx.program(vertex_shader=vs, fragment_shader=(sdir / 'present.frag').read_text(encoding='utf-8-sig'))
        self.hud_program = self.ctx.program(
            vertex_shader=vs,
            fragment_shader=(
                '#version 330\n'
                'uniform sampler2D overlay;\n'
                'uniform float hudAlpha;\n'
                'in vec2 uv; out vec4 frag;\n'
                'void main(){ vec4 c = texture(overlay, vec2(uv.x, 1. - uv.y)); frag = vec4(c.rgb, c.a * hudAlpha); }'
            ),
        )
        self.title_program = self.ctx.program(
            vertex_shader=vs,
            fragment_shader=(
                '#version 330\n'
                'uniform sampler2D titleTex;\n'
                'uniform float titleAlpha;\n'
                'in vec2 uv; out vec4 frag;\n'
                'void main(){ vec4 t = texture(titleTex, vec2(uv.x, 1. - uv.y)); frag = vec4(t.rgb, t.a * titleAlpha); }'
            ),
        )

        self.sky_vao = self.ctx.simple_vertex_array(self.sky_prog, self.quad_tri, 'in_pos')
        self.vol_vao = self.ctx.simple_vertex_array(self.vol_prog, self.quad_tri, 'in_pos')
        self.screen_vao = self.ctx.simple_vertex_array(self.screen, self.quad_tri, 'in_pos')
        self.hud_vao = self.ctx.simple_vertex_array(self.hud_program, self.quad_tri, 'in_pos')
        self.title_vao = self.ctx.simple_vertex_array(self.title_program, self.quad_tri, 'in_pos')

        self.title_cards = {}
        for card_key, fname in (('taiga', 'taiga_title.png'), ('run', 'run_title.png')):
            cpath = tdir / fname
            if cpath.exists():
                t_img = pygame.image.load(str(cpath))
                tsize = t_img.get_size()
                ttex = self.ctx.texture(tsize, 4, pygame.image.tobytes(t_img, 'RGBA'))
                ttex.build_mipmaps()
                ttex.repeat_x = False
                ttex.repeat_y = False
                ttex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
                ttex.anisotropy = min(8., self.ctx.max_anisotropy)
                self.title_cards[card_key] = (ttex, tsize)
        self.title_tex, self.title_size = self.title_cards.get('taiga', (None, (1, 1)))

        # Baked snow, noise, sky, stars, terrain, clouds, atmosphere LUT textures
        data = np.load(tdir / 'snow.npy')
        self.height_data = data[:, :, 0].astype('f4')
        self.snow = self.ctx.texture((data.shape[1], data.shape[0]), 4, data.tobytes(), dtype='f2')
        self.snow.build_mipmaps()
        self.snow.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.snow.anisotropy = min(8., self.ctx.max_anisotropy)

        img = pygame.image.load(str(tdir / 'noise.png'))
        self.noise = self.ctx.texture(img.get_size(), 4, pygame.image.tobytes(img, 'RGBA'))
        self.noise.build_mipmaps()
        self.noise.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)

        sky = np.load(tdir / 'sky-photo.npy')
        self.sky_photo = self.ctx.texture((sky.shape[1], sky.shape[0]), 4, sky.tobytes(), dtype='f2')
        self.sky_photo.build_mipmaps()
        self.sky_photo.repeat_y = False
        self.sky_photo.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)

        star_png = tdir / 'star-map.png'
        if star_png.exists():
            st_img = pygame.image.load(str(star_png))
            self.stars = self.ctx.texture(st_img.get_size(), 3, pygame.image.tobytes(st_img, 'RGB'))
        else:
            stars = np.load(tdir / 'star-map.npy')
            self.stars = self.ctx.texture((stars.shape[1], stars.shape[0]), 3, stars.tobytes(), dtype='f2')
        self.stars.build_mipmaps()
        self.stars.repeat_y = False
        self.stars.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)

        land = landscape_data()
        self.landscape = self.ctx.texture((1024, 1024), 3, land.tobytes(), dtype='f4')
        self.landscape.filter = (moderngl.LINEAR, moderngl.LINEAR)

        volume = np.load(tdir / 'cloud-volume.npy')
        self.volume = self.ctx.texture3d((96, 96, 96), 2, volume.tobytes())
        self.volume.build_mipmaps()
        self.volume.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)

        lut = np.load(tdir / 'atmosphere.npy')
        self.atmosphere = self.ctx.texture3d((96, 48, 40), 3, lut.tobytes(), dtype='f2')
        self.atmosphere.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.atmosphere.repeat_x = False
        self.atmosphere.repeat_y = False
        self.atmosphere.repeat_z = False

        self.footprints = Footprints()
        self.imprints = self.ctx.texture((768, 768), 1, self.footprints.height.tobytes(), dtype='f4')
        self.imprints.filter = (moderngl.LINEAR, moderngl.LINEAR)

        crystal = pygame.image.load(str(tdir / 'crystals.png'))
        self.crystals = self.ctx.texture(crystal.get_size(), 4, pygame.image.tobytes(crystal, 'RGBA'))
        self.crystals.build_mipmaps()
        self.crystals.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)

        # Directional shadow map (1536x1536 for silky tree & cabin shadows!)
        self.shadow_size = 1536
        self.shadow_depth = self.ctx.depth_texture((self.shadow_size, self.shadow_size))
        self.shadow_depth.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.shadow_depth.repeat_x = False
        self.shadow_depth.repeat_y = False
        self.shadow_fbo = self.ctx.framebuffer(depth_attachment=self.shadow_depth)

        # Static terrain clipmap & lake ice meshes
        clip_v, clip_i = build_clipmap_mesh()
        self.clip_vbo = self.ctx.buffer(clip_v.tobytes())
        self.clip_ibo = self.ctx.buffer(clip_i.tobytes())
        self.clip_vao = self.ctx.vertex_array(
            self.terrain_prog,
            [(self.clip_vbo, '2f 1f 2f', 'in_local', 'in_cell', 'in_stitch')],
            self.clip_ibo,
        )

        ice_v, ice_i = build_ice_mesh()
        self.ice_vbo = self.ctx.buffer(ice_v.tobytes())
        self.ice_ibo = self.ctx.buffer(ice_i.tobytes())
        self.ice_vao = self.ctx.vertex_array(self.ice_prog, [(self.ice_vbo, '3f', 'in_pos')], self.ice_ibo)

        # Procedural instanced winter scenery meshes & dynamic instance buffers
        self.scatter = BiomeScatter()
        self.prop_meshes = {}
        self.inst_capacity = 4000
        for name, builder in (
            ('spruce', build_spruce_mesh),
            ('pine', build_pine_mesh),
            ('birch', build_birch_snag_mesh),
            ('rock', build_rock_mesh),
            ('crag', build_spire_rock_mesh),
            ('fallen_log', build_fallen_log_mesh),
            ('dock', build_dock_mesh),
            ('rowboat', build_rowboat_mesh),
            ('outpost', build_outpost_mesh),
            ('red_tree', build_red_tree_mesh),
            ('figure', build_figure_mesh),
            ('monolith', build_monolith_mesh),
        ):
            mv, mi = builder()
            vbo = self.ctx.buffer(mv.tobytes())
            ibo = self.ctx.buffer(mi.tobytes())
            inst_buf = self.ctx.buffer(reserve=self.inst_capacity * 8 * 4)
            vao = self.ctx.vertex_array(
                self.props_prog,
                [
                    (vbo, '3f 3f 1f 1f 1f 3f', 'in_pos', 'in_norm', 'in_snow', 'in_sway', 'in_mat', 'in_col'),
                    (inst_buf, '4f 4f /i', 'instA', 'instB'),
                ],
                ibo,
            )
            sh_vao = self.ctx.vertex_array(
                self.shadow_prog,
                [
                    (vbo, '3f 16x 1f 16x', 'in_pos', 'in_sway'),
                    (inst_buf, '4f 4f /i', 'instA', 'instB'),
                ],
                ibo,
            )
            self.prop_meshes[name] = (vao, sh_vao, inst_buf)

        # Bind static sampler units across programs
        if 'frame' in self.screen:
            self.screen['frame'] = 0
        for prog in (self.sky_prog, self.terrain_prog, self.ice_prog, self.props_prog, self.chars_prog, self.vol_prog):
            for uname, unit in (
                ('snow', 0), ('noiseTex', 1), ('skyPhoto', 2), ('cloudVolume', 3),
                ('atmosphere', 4), ('footprints', 5), ('landscape', 8), ('starMap', 9),
                ('shadowMap', 10), ('sceneColor', 11), ('depthMap', 7), ('charTex', 14),
            ):
                if uname in prog:
                    prog[uname] = unit

        # Baked 15-bone GPU-skinned characters + optional Meshy.ai / Mixamo baked clips (`assets/chars/anims/*.npz`)
        self.char_models = {}
        char_dir = chars_dir(ROOT)
        baked_clips = load_baked_clips(char_dir / 'anims')
        for cname in (
            'player_goth',
            'roam_killer1', 'roam_killer2', 'roam_killer3', 'roam_killer4',
            'roam_monster', 'roam_monster2', 'roam_monster3',
            'roam_scissors',
        ):
            npz_p = char_dir / f'{cname}.npz'
            png_p = char_dir / f'{cname}.png'
            if npz_p.exists() and png_p.exists():
                z = np.load(npz_p)
                cvbo = self.ctx.buffer(z['verts'].astype('f4').tobytes())
                cibo = self.ctx.buffer(z['indices'].astype('u4').tobytes())
                cvao = self.ctx.vertex_array(
                    self.chars_prog,
                    [(cvbo, '3f 3f 2f 4f 4f', 'in_pos', 'in_norm', 'in_uv', 'in_bones', 'in_weights')],
                    cibo,
                )
                cim = pygame.image.load(str(png_p))
                ctex = self.ctx.texture(cim.get_size(), 3, pygame.image.tobytes(cim, 'RGB'))
                ctex.filter = (moderngl.NEAREST, moderngl.NEAREST)
                rk = str(z['rig_kind']) if 'rig_kind' in z else 'humanoid'
                sa = z['shear_axis'] if 'shear_axis' in z else None
                rig = CharacterRig(
                    z['joints'], z['parents'],
                    float(z['rest_arm_rad']), float(z['torso_half_w']), float(z['height']),
                    rig_kind=rk, shear_axis=sa, clips=baked_clips,
                )
                self.char_models[cname] = (cvao, ctex, rig)

        # AAA Concentric 3D Wind-Sheared Rain-Sheet Cylinders + seamless multi-channel rain texture
        rs_img = pygame.image.load(str(tdir / 'rain_sheet.png'))
        self.rain_sheet_tex = self.ctx.texture(rs_img.get_size(), 4, pygame.image.tobytes(rs_img, 'RGBA'))
        self.rain_sheet_tex.build_mipmaps()
        self.rain_sheet_tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        rc_v, rc_i = build_rain_cylinders_mesh()
        self.rain_cyl_vbo = self.ctx.buffer(rc_v.tobytes())
        self.rain_cyl_ibo = self.ctx.buffer(rc_i.tobytes())
        self.rain_sheets_prog = self.ctx.program(
            vertex_shader=_load_shader('rain_sheets.vert'),
            fragment_shader=_load_shader('rain_sheets.frag'),
        )
        self.rain_sheets_vao = self.ctx.vertex_array(
            self.rain_sheets_prog,
            [(self.rain_cyl_vbo, '3f 2f 1f', 'in_pos', 'in_uv', 'in_layer')],
            self.rain_cyl_ibo,
        )
        for uname, unit in (('depthMap', 7), ('rainSheet', 13), ('landscape', 8), ('cloudVolume', 3)):
            if uname in self.rain_sheets_prog:
                self.rain_sheets_prog[uname] = unit

        # Snow & rain particles
        self.particles = GpuSnowParticles(self.ctx, self.ground, self.snow, self.landscape)
        self.particles.biome_id = 0
        self.particle_count = self.particles.count
        self.flakes = self.ctx.program(
            vertex_shader=(sdir / 'flakes.vert').read_text(encoding='utf-8-sig'),
            fragment_shader=(sdir / 'flakes.frag').read_text(encoding='utf-8-sig'),
        )
        corners = np.array([[-1, -1], [1, -1], [-1, 1], [-1, 1], [1, -1], [1, 1]], dtype='f4')
        self.quad_buffer = self.ctx.buffer(corners.tobytes())
        self.flake_vaos = [
            self.ctx.vertex_array(
                self.flakes,
                [(self.quad_buffer, '2f', 'corner'), (b, '3f 3f 3f 3f 4x /i', 'position', 'velocity', 'shape', 'character')],
            )
            for b in self.particles.buffers
        ]
        self.rain_program = self.ctx.program(
            vertex_shader=_load_shader('rain.vert'),
            fragment_shader=(sdir / 'rain.frag').read_text(encoding='utf-8-sig'),
        )
        self.rain_vao = self.ctx.simple_vertex_array(self.rain_program, self.quad_buffer, 'corner')
        self.rain_program['landscape'] = 8
        self.rain_program['depthMap'] = 7
        if 'cloudVolume' in self.rain_program:
            self.rain_program['cloudVolume'] = 3
        # Ground impact splashes (flat ripple + droplet crown per instance pair), planted on real terrain.
        self.splash_program = self.ctx.program(
            vertex_shader=_load_shader('rain_splash.vert'),
            fragment_shader=_load_shader('rain_splash.frag'),
        )
        self.splash_vao = self.ctx.simple_vertex_array(self.splash_program, self.quad_buffer, 'corner')
        for uname, unit in (('landscape', 8), ('depthMap', 7), ('cloudVolume', 3)):
            if uname in self.splash_program:
                self.splash_program[uname] = unit
        self.ember_program = self.ctx.program(
            vertex_shader=(sdir / 'embers.vert').read_text(encoding='utf-8-sig'),
            fragment_shader=(sdir / 'embers.frag').read_text(encoding='utf-8-sig'),
        )
        self.ember_vao = self.ctx.simple_vertex_array(self.ember_program, self.quad_buffer, 'corner')
        self.ember_program['depthMap'] = 7
        self.flakes['crystals'] = 6
        self.flakes['depthMap'] = 7
        self.flakes['sceneColor'] = 12

        # Framebuffers (created in resize)
        self.target = None
        self.hdr_color = None
        self.depth_lin = None
        self.hw_depth = None
        self.ldr_target = None
        self.ldr_color = None
        self.resize(size, scale)

        self.ui_texture = None
        self.ui_key = None
        self.ui_rect = None
        self.last_visible_instances = 0

    def resize(self, size, scale=None):
        self.size = size
        if scale is not None:
            self.scale = scale
        w, h = size
        if self.scale >= .99:
            internal = (max(240, w // self.pixel_size), max(150, h // self.pixel_size))
        else:
            internal = (max(240, int(w * self.scale / self.pixel_size)), max(150, int(h * self.scale / self.pixel_size)))
        if self.target:
            self.target.release()
            self.hdr_color.release()
            self.depth_lin.release()
            self.hw_depth.release()
            self.ldr_target.release()
            self.ldr_color.release()
        self.hdr_color = self.ctx.texture(internal, 3, dtype='f2')
        self.hdr_color.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.depth_lin = self.ctx.texture(internal, 1, dtype='f4')
        self.depth_lin.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.hw_depth = self.ctx.depth_texture(internal)
        self.target = self.ctx.framebuffer(color_attachments=[self.hdr_color, self.depth_lin], depth_attachment=self.hw_depth)
        self.ldr_color = self.ctx.texture(internal, 3)
        self.ldr_color.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.ldr_target = self.ctx.framebuffer(color_attachments=[self.ldr_color])

    def _snow_micro(self, x, z):
        n = self.height_data.shape[0]
        fx = np.asarray(x) * n / 32. - .5
        fz = np.asarray(z) * n / 32. - .5
        ix = np.floor(fx).astype(int)
        iz = np.floor(fz).astype(int)
        ax = fx - ix
        az = fz - iz
        h = self.height_data
        micro = (h[iz % n, ix % n] * (1 - ax) + h[iz % n, (ix + 1) % n] * ax) * (1 - az)
        micro += (h[(iz + 1) % n, ix % n] * (1 - ax) + h[(iz + 1) % n, (ix + 1) % n] * ax) * az
        return micro

    def ground(self, x, z):
        if self.biome_id < 0:
            from world import dune_height
            return dune_height(x, z) + self._snow_micro(x, z) * 0.28
        return walkable_height(x, z, self.biome_id, self._snow_micro)

    def _set_common(self, prog, pos, sun, daylight, starlight, t, gust, wind_travel, cycle, light_vp_bytes, lantern_pos, lantern_int, red_tree_dark=0.0):
        for name, val in (
            ('camera', tuple(float(v) for v in pos)),
            ('sun', tuple(float(v) for v in sun)),
            ('moonDir', tuple(float(v) for v in MOON_DIR)),
            ('daylight', float(daylight)),
            ('starlight', float(starlight)),
            ('time', float(t)),
            ('gust', float(gust)),
            ('overcast', float(cycle.overcast)),
            ('snowfall', float(cycle.snowfall)),
            ('rain', float(cycle.rain)),
            ('iceFog', float(cycle.ice_fog)),
            ('haloStrength', float(cycle.halo_strength)),
            ('auroraStrength', float(cycle.aurora)),
            ('whiteout', float(cycle.whiteout)),
            ('windTravel', (float(wind_travel[0]), float(wind_travel[1]))),
            ('lanternPos', tuple(float(v) for v in lantern_pos)),
            ('lanternIntensity', float(lantern_int)),
            ('redTreeDark', float(red_tree_dark)),
            ('biomeId', int(self.biome_id)),
        ):
            if name in prog:
                prog[name] = val
        if 'lightVP' in prog:
            prog['lightVP'].write(light_vp_bytes)

    def draw(
        self, pos, basis, t, gust, wind_travel, breath, dt=1 / 60, cycle=None, air=None, wind=None,
        breath_phase=0.0, shelter_mask=0.0, lantern_mul=1.0, extra_props=None, red_tree_dark=0.0,
        player_body=None, roamers=None, tan_half_fov=0.63, red_tree_shake=0.0, red_tree_sink=0.0,
    ):
        c = self.ctx
        if cycle is None:
            cycle = WinterWeatherCycle(0)
        sun, daylight, starlight = cycle.sun_vector
        if air is None:
            air = WinterAir.sample(t, gust, cycle.storm, 0. if daylight > 0.3 else 1440.)
        wind_vec = (0., 0.) if wind is None else (float(wind[0]), float(wind[1]))

        # Simulate snow particles only when needed (skip in pure rain or dead-dry calm)
        active_snow = (cycle.rain < 0.98) and (cycle.snowfall > 0.01 or cycle.ground_drift > 0.02 or air.crystals > 0.02)
        if active_snow:
            self.particles.biome_id = self.biome_id
            self.particles.storm = cycle.storm
            self.particles.update(pos, t, dt)

        self.footprints.follow(pos[[0, 2]])
        self.footprints.erode_gpu(dt, gust)
        if self.footprints.dirty:
            self.imprints.write(self.footprints.height)
            self.footprints.dirty = False

        # Bind shared textures once
        self.snow.use(0)
        self.noise.use(1)
        self.sky_photo.use(2)
        self.volume.use(3)
        self.atmosphere.use(4)
        self.imprints.use(5)
        self.landscape.use(8)
        self.stars.use(9)

        # Lantern warmth glows brighter in twilight/night/blizzard/rain, softer in bright Low Sun
        lantern_pos = lantern_world_pos(self.biome_id)
        lantern_int = ((0.55 + 1.15 * (1.0 - daylight * (1.0 - cycle.overcast * 0.75))) * float(lantern_mul)) if self.biome_id == 3 else 0.0
        outpost_c = (0.0, outpost_base_y(), 0.0) if self.biome_id == 3 else (0.0, -9999.0, 0.0)

        # Matrices (synchronized optical FOV across raster geometry, sky, volumetrics & snow flakes!)
        thf = max(0.35, float(tan_half_fov))
        vp_bytes = camera_view_proj(pos, basis, self.target.size, tan_half_fov=thf).T.copy().tobytes()
        key_dir = sun if daylight > 0.1 else MOON_DIR
        light_vp_bytes = light_view_proj(pos, key_dir, radius=85.0, shadow_res=self.shadow_size).T.copy().tobytes()
        forward = basis[:, 2]

        # ---- PASS 1: Directional Shadow Map (Sun or Moon!) ----
        c.enable(moderngl.DEPTH_TEST)
        c.depth_func = '<'
        c.disable(moderngl.BLEND | moderngl.CULL_FACE)
        self.shadow_fbo.use()
        c.viewport = (0, 0, self.shadow_size, self.shadow_size)
        self.shadow_fbo.clear(depth=1.0)
        self.shadow_prog['lightVP'].write(light_vp_bytes)
        self.shadow_prog['time'] = float(t)
        self.shadow_prog['gust'] = float(gust)
        self.shadow_prog['wind'] = wind_vec

        shadow_vis = self.scatter.visible(self.biome_id, pos, forward, shadow=True)
        for name, arr in shadow_vis.items():
            cnt = min(len(arr), self.inst_capacity)
            if cnt > 0:
                self.shadow_prog['redTreeShake'] = float(red_tree_shake) if name == 'red_tree' else 0.0
                self.shadow_prog['redTreeSink'] = float(red_tree_sink) if name == 'red_tree' else 0.0
                _, sh_vao, inst_buf = self.prop_meshes[name]
                inst_buf.write(arr[:cnt].tobytes())
                sh_vao.render(moderngl.TRIANGLES, instances=cnt)

        # ---- PASS 2: Hardware-Rasterized Opaque World into HDR Internal FBO ----
        self.shadow_depth.use(10)
        self.target.use()
        c.viewport = (0, 0, *self.target.size)
        c.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)
        cam_ground_y = float(biome_macro_height(float(pos[0]), float(pos[2]), self.biome_id))

        # 2a. Terrain Clipmap Mesh (~44k triangles, 35 cm near player to 2.5 km peaks!)
        tp = self.terrain_prog
        self._set_common(tp, pos, sun, daylight, starlight, t, gust, wind_travel, cycle, light_vp_bytes, lantern_pos, lantern_int, red_tree_dark)
        tp['viewProj'].write(vp_bytes)
        tp['footprintCenter'] = (float(self.footprints.center[0]), float(self.footprints.center[1]))
        tp['footprintDecay'] = float(self.footprints.decay)
        tp['camGroundY'] = cam_ground_y
        self.clip_vao.render(moderngl.TRIANGLES)

        # 2b. Frozen Lake Glacial Black Ice Sheet (biome == 1)
        if self.biome_id == 1:
            ip = self.ice_prog
            self._set_common(ip, pos, sun, daylight, starlight, t, gust, wind_travel, cycle, light_vp_bytes, lantern_pos, lantern_int, red_tree_dark)
            ip['viewProj'].write(vp_bytes)
            ip['camGroundY'] = cam_ground_y
            self.ice_vao.render(moderngl.TRIANGLES)

        # 2c. CPU-Frustum-Culled Instanced Winter Scenery
        pp = self.props_prog
        self._set_common(pp, pos, sun, daylight, starlight, t, gust, wind_travel, cycle, light_vp_bytes, lantern_pos, lantern_int, red_tree_dark)
        pp['viewProj'].write(vp_bytes)
        pp['wind'] = wind_vec
        pp['camGroundY'] = cam_ground_y
        max_prop_dist = 180.0 if cycle.whiteout > 0.8 else 380.0
        vis = self.scatter.visible(self.biome_id, pos, forward, max_dist=max_prop_dist, shadow=False)
        if extra_props:
            for ename, earr in extra_props.items():
                if earr is not None and len(earr) > 0:
                    vis[ename] = earr
        total_inst = 0
        for name, arr in vis.items():
            cnt = min(len(arr), self.inst_capacity)
            if cnt > 0:
                pp['redTreeShake'] = float(red_tree_shake) if name == 'red_tree' else 0.0
                pp['redTreeSink'] = float(red_tree_sink) if name == 'red_tree' else 0.0
                vao, _, inst_buf = self.prop_meshes[name]
                inst_buf.write(arr[:cnt].tobytes())
                vao.render(moderngl.TRIANGLES, instances=cnt)
                total_inst += cnt
        self.last_visible_instances = total_inst

        # 2c-bis. 15-Bone GPU-Skinned PSX Characters (first-person goth body + 3 roaming horror figures!)
        if self.char_models and (player_body is not None or roamers):
            cp = self.chars_prog
            self._set_common(cp, pos, sun, daylight, starlight, t, gust, wind_travel, cycle, light_vp_bytes, lantern_pos, lantern_int, red_tree_dark)
            cp['viewProj'].write(vp_bytes)
            cp['camGroundY'] = cam_ground_y
            if player_body is not None and 'player_goth' in self.char_models:
                b_pos, b_yaw, b_phase, b_amp, b_sprint, b_air = player_body
                cvao, ctex, rig = self.char_models['player_goth']
                ctex.use(14)
                mats = rig.compute_skin_matrices(
                    b_phase, b_amp, float(t),
                    seed_phase=0.0, archetype='player',
                    sprint=float(b_sprint), airborne=float(b_air),
                )
                cp['boneMats'].write(mats.transpose(0, 2, 1).copy().tobytes())
                cp['charPos'] = (float(b_pos[0]), float(b_pos[1]), float(b_pos[2]))
                cp['charYaw'] = float(b_yaw)
                cp['charScale'] = 1.0
                # Cull interior backfaces (CW front-face in left-handed clip space) so looking straight down is always solid!
                c.enable(moderngl.CULL_FACE)
                c.front_face = 'cw'
                cvao.render(moderngl.TRIANGLES)
                c.front_face = 'ccw'
                c.disable(moderngl.CULL_FACE)
            if roamers:
                for rm in roamers:
                    entry = self.char_models.get(rm.model_key)
                    if entry is None:
                        continue
                    cvao, ctex, rig = entry
                    ctex.use(14)
                    mats = rig.compute_skin_matrices(
                        float(rm.walk_phase), float(rm.walk_amp), float(t),
                        seed_phase=float(rm.seed_phase), archetype=rm.archetype,
                        head_yaw=float(rm.head_yaw), head_pitch=float(rm.head_pitch),
                        head_roll=float(rm.head_roll), staring=float(rm.staring),
                        peek_lean=float(rm.peek_lean), head_shake=float(rm.head_shake),
                        shear_phase=float(rm.shear_phase) if rm.archetype == 'scissors' else None,
                    )
                    cp['boneMats'].write(mats.transpose(0, 2, 1).copy().tobytes())
                    cp['charPos'] = (float(rm.pos[0]), float(rm.pos[1]), float(rm.pos[2]))
                    cp['charYaw'] = float(rm.yaw)
                    cp['charScale'] = float(rm.scale)
                    cvao.render(moderngl.TRIANGLES)

        # 2d. Atmospheric Sky Pass at far plane (hardware early-Z skips all occluded pixels!)
        c.depth_func = '<='
        sp = self.sky_prog
        self._set_common(sp, pos, sun, daylight, starlight, t, gust, wind_travel, cycle, light_vp_bytes, lantern_pos, lantern_int, red_tree_dark)
        sp['resolution'] = self.target.size
        sp['basis'].write(basis.T.copy().tobytes())
        sp['tanHalfFov'] = thf
        self.sky_vao.render(moderngl.TRIANGLES)

        # ---- PASS 3: Volumetric Spindrift, Whiteout Curtains, Lantern Halo & Filmic Tonemap ----
        c.disable(moderngl.DEPTH_TEST)
        self.ldr_target.use()
        c.viewport = (0, 0, *self.target.size)
        self.hdr_color.use(11)
        self.depth_lin.use(7)
        vp = self.vol_prog
        self._set_common(vp, pos, sun, daylight, starlight, t, gust, wind_travel, cycle, light_vp_bytes, lantern_pos, lantern_int, red_tree_dark)
        vp['resolution'] = self.target.size
        vp['basis'].write(basis.T.copy().tobytes())
        vp['tanHalfFov'] = thf
        vp['breath'] = float(breath)
        vp['breathPhase'] = float(breath_phase)
        vp['snowTempCold'] = float(cycle.snow_temp_cold)
        vp['wind'] = wind_vec
        vp['exposure'] = float(self.exposure)
        vp['groundDriftAmt'] = float(cycle.ground_drift)
        if 'shelterMask' in vp:
            vp['shelterMask'] = float(shelter_mask)
        vp['outpostCenter'] = outpost_c
        self.vol_vao.render(moderngl.TRIANGLES)

        # ---- PASS 3b: Cohesive Retro 2x2 Bayer-Dithered Rain Sheets, Streaks & Ground Splashes ----
        # Rendered directly into self.ldr_target BEFORE Pass 4 (present.frag) so rain curtains,
        # wind-slanted streaks, and slope-aligned puddle/ice splashes share the exact retro pixel grid & Bayer dithering!
        if cycle.rain > .001:
            self.depth_lin.use(7)
            c.enable(moderngl.BLEND)
            c.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)

            # 3b-i. 4-Layer Concentric Wind-Sheared Rain-Sheet Cylinders (uneven sweeping squall pockets!)
            self.rain_sheet_tex.use(13)
            rs = self.rain_sheets_prog
            rs['camera'] = tuple(float(v) for v in pos)
            rs['viewProj'].write(vp_bytes)
            rs['resolution'] = self.target.size
            rs['wind'] = wind_vec
            rs['windTravel'] = (float(wind_travel[0]), float(wind_travel[1]))
            rs['outpostCenter'] = outpost_c
            rs['lanternPos'] = tuple(float(v) for v in lantern_pos)
            rs['time'] = float(t)
            rs['rain'] = float(cycle.rain)
            rs['gust'] = float(gust)
            rs['daylight'] = float(daylight)
            rs['lanternIntensity'] = float(lantern_int)
            rs['redTreeDark'] = float(red_tree_dark)
            rs['biomeId'] = int(self.biome_id)
            self.rain_sheets_vao.render(moderngl.TRIANGLES)

            # 3b-ii. Wind-slanted close/mid rain needles (weighted by squall pockets) + Timber Outpost eave drips
            q = self.rain_program
            q['camera'] = tuple(float(v) for v in pos)
            q['viewProj'].write(vp_bytes)
            q['resolution'] = self.target.size
            q['time'] = float(t)
            q['rain'] = float(cycle.rain)
            q['daylight'] = float(daylight)
            q['redTreeDark'] = float(red_tree_dark)
            q['wind'] = wind_vec
            q['windTravel'] = (float(wind_travel[0]), float(wind_travel[1]))
            q['biomeId'] = int(self.biome_id)
            q['outpostCenter'] = outpost_c
            q['lanternPos'] = tuple(float(v) for v in lantern_pos)
            q['lanternIntensity'] = float(lantern_int)
            self.rain_vao.render(moderngl.TRIANGLES, instances=RAIN_EAVE_START + 180 if self.biome_id == 3 else RAIN_EAVE_START)

            # 3b-iii. Slope-aligned visible puddle/ice/eave ripples & delicate micro-spray splashes
            sp_s = self.splash_program
            for uname, val in (
                ('camera', tuple(float(v) for v in pos)),
                ('resolution', self.target.size),
                ('time', float(t)),
                ('rain', float(cycle.rain)),
                ('daylight', float(daylight)),
                ('redTreeDark', float(red_tree_dark)),
                ('windTravel', (float(wind_travel[0]), float(wind_travel[1]))),
                ('outpostCenter', outpost_c),
                ('lanternPos', tuple(float(v) for v in lantern_pos)),
                ('lanternIntensity', float(lantern_int)),
                ('biomeId', int(self.biome_id)),
            ):
                if uname in sp_s:
                    sp_s[uname] = val
            sp_s['viewProj'].write(vp_bytes)
            self.splash_vao.render(moderngl.TRIANGLES, instances=RAIN_SPLASH_COUNT * 2)
            c.disable(moderngl.BLEND)

        # ---- PASS 4: Crisp Constant Integer Pixel Grid + Constant 4x4 Ordered Bayer Dithering ----
        c.screen.use()
        c.viewport = (0, 0, *self.size)
        self.ldr_color.use(0)
        self.screen['internalSize'] = self.target.size
        self.screen['colorSteps'] = CONSTANT_DITHER_STEPS
        self.screen_vao.render(moderngl.TRIANGLES)

        # ---- PASS 5: Native-Res Depth-Tested Snow Crystals & Campfire Embers ----
        self.depth_lin.use(7)
        self.crystals.use(6)
        self.ldr_color.use(12)
        c.enable(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)
        c.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        if active_snow and self.particle_count > 0:
            f = self.flakes
            f['camera'] = tuple(float(v) for v in pos)
            f['basis'].write(basis.T.copy().tobytes())
            f['resolution'] = self.size
            f['tanHalfFov'] = thf
            f['time'] = float(t)
            f['sun'] = tuple(float(v) for v in sun)
            f['daylight'] = float(daylight)
            f['whiteout'] = float(cycle.whiteout)
            f['crystalAir'] = float(air.crystals)
            f['rain'] = float(cycle.rain)
            f['snowfall'] = float(cycle.snowfall)
            f['groundDriftAmt'] = float(cycle.ground_drift)
            f['flakeScale'] = float(cycle.flake_scale)
            f['biomeId'] = int(self.biome_id)
            f['outpostCenter'] = outpost_c
            f['lanternPos'] = tuple(float(v) for v in lantern_pos)
            f['lanternIntensity'] = float(lantern_int)
            f['redTreeDark'] = float(red_tree_dark)
            self.flake_vaos[self.particles.index].render(moderngl.TRIANGLES, instances=self.particle_count)

        # Warm glowing embers rising softly out of the Timber Outpost stone campfire ring!
        if self.biome_id == 3 and red_tree_dark < 0.99:
            ep = self.ember_program
            ep['camera'] = tuple(float(v) for v in pos)
            ep['viewProj'].write(vp_bytes)
            ep['resolution'] = self.size
            ep['time'] = float(t)
            ep['wind'] = wind_vec
            hp = hearth_world_pos(3)
            ep['hearthPos'] = (float(hp[0]), float(hp[1]), float(hp[2]))
            ep['emberFade'] = max(0.0, 1.0 - float(red_tree_dark) * 1.15)
            c.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE)
            self.ember_vao.render(moderngl.TRIANGLES, instances=72)
            c.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        c.disable(moderngl.BLEND)

    def draw_title(self, alpha: float, scale_mul: float = 1.0, kind: str = 'taiga'):
        """Render high-res Pocket-style wordmark ('taiga' boot slam or night-only dark-mode 'run')."""
        card = self.title_cards.get(kind)
        if card is None or alpha <= 0.002:
            return
        ttex, (tw, th) = card
        w, h = self.size
        aspect = tw / max(1, th)
        # Command ~90% of the screen width (or 72% height) with zero shadow underneath!
        draw_w = min(w * 0.90, h * 0.72 * aspect) * scale_mul
        draw_h = draw_w / aspect
        vx = int(round((w - draw_w) * 0.5))
        vy = int(round((h - draw_h) * 0.50))
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        self.ctx.viewport = (vx, vy, max(1, int(round(draw_w))), max(1, int(round(draw_h))))
        ttex.use(0)
        self.title_program['titleTex'] = 0
        self.title_program['titleAlpha'] = float(max(0.0, min(1.0, alpha)))
        self.title_vao.render(moderngl.TRIANGLES)
        self.ctx.viewport = (0, 0, w, h)
        self.ctx.disable(moderngl.BLEND)

    def interface(self, ui, cycle, prefs, audio, notice='', biome_id=0, hud_alpha: float = 1.0):
        ui.layout(self.size, cycle, prefs, audio, biome_id)
        hovered = ui.hovered_index(self.size)
        key = (
            ui.open, ui.collapsed, ui.focus, ui.keyboard, ui.revision,
            biome_id, cycle.index, round(cycle.progress * 20),
            getattr(audio, 'muted', False), bool(prefs.get('monsters', False)), self.size, hovered, notice,
        )
        if key != self.ui_key:
            surface, self.ui_rect = ui.draw(self.size, cycle, prefs, audio, notice, biome_id)
            raw = pygame.image.tobytes(surface, 'RGBA')
            if self.ui_texture is None or self.ui_texture.size != surface.get_size():
                if self.ui_texture:
                    self.ui_texture.release()
                self.ui_texture = self.ctx.texture(surface.get_size(), 4, raw)
            else:
                self.ui_texture.write(raw)
            self.ui_key = key
        alpha = max(0.0, min(1.0, float(hud_alpha)))
        if alpha <= 0.005:
            return
        rect = self.ui_rect
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        self.ctx.viewport = (rect.x, self.size[1] - rect.bottom, rect.width, rect.height)
        self.ui_texture.use(0)
        self.hud_program['overlay'] = 0
        self.hud_program['hudAlpha'] = alpha
        self.hud_vao.render(moderngl.TRIANGLES)
        self.ctx.viewport = (0, 0, *self.size)
        self.ctx.disable(moderngl.BLEND)

    def screenshot(self, path):
        data = self.ctx.screen.read(components=3, viewport=(0, 0, *self.size), alignment=1)
        surf = pygame.image.frombytes(data, self.size, 'RGB', True)
        pygame.image.save(surf, str(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--windowed', action='store_true')
    parser.add_argument('--smoke', type=float, default=0)
    parser.add_argument('--capture', type=str)
    parser.add_argument('--tour', action='store_true')
    parser.add_argument('--time', type=float, default=0)
    parser.add_argument('--state', type=int, choices=range(len(WEATHER_PRESETS)), default=0)
    parser.add_argument('--biome', type=int, choices=range(len(BIOME_LABELS)), default=0)
    parser.add_argument('--yaw', type=float, default=None)
    parser.add_argument('--pitch', type=float, default=None)
    parser.add_argument('--scale', type=float, default=None)
    parser.add_argument('--report', type=str)
    parser.add_argument('--hidden', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--silent', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--size', default=None, help=argparse.SUPPRESS)
    parser.add_argument('--event-script', default=None, help=argparse.SUPPRESS)
    parser.add_argument('--settings', default=None, help=argparse.SUPPRESS)
    parser.add_argument('--photo-dir', default=None, help=argparse.SUPPRESS)
    parser.add_argument('--start-xz', type=float, nargs=2, default=None, help=argparse.SUPPRESS)
    parser.add_argument('--no-ui', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--collapsed', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--intro', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--red-dark', type=float, default=0.0, help=argparse.SUPPRESS)
    parser.add_argument('--run-card', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--dark-converge', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--inspect-scissors', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--open-ui', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--monsters', dest='monsters_override', action='store_true', default=None, help=argparse.SUPPRESS)
    parser.add_argument('--no-monsters', dest='monsters_override', action='store_false', help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.silent:
        os.environ['SDL_AUDIODRIVER'] = 'dummy'
    pygame.mixer.pre_init(44100, -16, 2, 1024)
    pygame.init()
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
    desktop = pygame.display.get_desktop_sizes()[0]
    windowed = args.windowed or args.hidden
    size = (1280, 800) if windowed else desktop
    if args.size:
        size = tuple(max(m, int(v)) for v, m in zip(args.size.lower().split('x'), (640, 480)))
    hidden_flag = pygame.HIDDEN if args.hidden else 0
    flags = pygame.OPENGL | pygame.DOUBLEBUF | hidden_flag | (pygame.RESIZABLE if windowed else pygame.FULLSCREEN)
    pygame.display.set_mode(size, flags, vsync=0 if args.hidden else 1)
    pygame.display.set_caption('TAIGA')
    pygame.display.set_icon(pygame.image.load(str(textures_dir(ROOT) / 'icon.png')))

    settings_path = Path(args.settings) if args.settings else HOME / 'Settings.json'
    prefs = preferences.load(settings_path)
    if args.monsters_override is not None:
        prefs['monsters'] = bool(args.monsters_override)
    elif args.inspect_scissors:
        prefs['monsters'] = True
    renderer = Renderer(size, prefs['scale'] if args.scale is None else max(.5, min(1., args.scale)))
    renderer.pixel_size = prefs['pixels']
    renderer.dither_level = prefs['dither']
    renderer.biome_id = args.biome
    renderer.resize(size)

    soundscape = WinterSoundscape(ROOT, silent=args.silent)
    soundscape.piano_enabled = prefs['piano']
    muted = False
    cycle = WinterWeatherCycle(args.state)
    ui = FieldUI(ROOT)
    if args.collapsed:
        ui.collapsed = True
        ui.open = False
    if args.open_ui:
        ui.collapsed = False
        ui.open = True

    captured = not args.smoke and not ui.open and not args.hidden
    pygame.event.set_grab(captured)
    pygame.mouse.set_visible(not captured)
    _set_sdl_relative_mouse(captured)
    pygame.mouse.get_rel()

    sx, sz, syaw, spitch = spawn_view(args.biome)
    if args.start_xz:
        sx, sz = args.start_xz
    yaw = syaw if args.yaw is None else args.yaw
    pitch = spitch if args.pitch is None else args.pitch
    pos = np.array([sx, 1.68, sz], dtype='f4')
    eye_ground_y = renderer.ground(float(pos[0]), float(pos[2]))
    pos[1] += eye_ground_y
    velocity = np.zeros(2)

    t = args.time
    elapsed = 0.
    wind_travel = np.zeros(2, dtype='f4')
    distance = 0.
    phase = 0.
    assist = WalkAssist()
    pending_photo = False
    photos = []
    g, wind = cycle.sample_wind(t, weather)
    air = WinterAir.sample(t, g, cycle.storm, 0. if cycle.sun_vector[1] > 0.3 else 1440.)

    running = True
    notice = ''
    notice_until = 0.
    quality_hold = 0.
    frame_work = deque(maxlen=7200)
    frame_sleep = deque(maxlen=7200)
    frames = deque(maxlen=7200)
    render_times = deque(maxlen=7200)
    start = clock.perf_counter()
    last = start
    active = True
    input_events = []
    ui_actions = []
    scripted = json.loads(Path(args.event_script).read_text()) if args.event_script else []
    scripted.sort(key=lambda e: e['at'])
    queries = [renderer.ctx.query(time=True) for _ in range(4)]
    frame_number = 0
    last_ui_hover = -1
    look_dx = 0.0
    look_dy = 0.0

    # Jumping, input buffer & grounded landing spring physics
    jump_y = 0.0
    jump_vy = 0.0
    coyote_t = 0.0
    jump_buf_t = 0.0
    land_dip = 0.0
    land_dip_v = 0.0

    # Exertion & Dark Mode panic-synced human breathing (pitch-preserved WSOLA fast breath when creatures close in!)
    exertion = 0.0
    panic_breath = 0.0
    breath_clock = 0.25
    breath_state = 'in'

    # Pocket-style Taiga boot slam + night-only dark-mode Run slam card (deep sub-bass + woman warning!)
    intro_enabled = (not args.smoke) or args.intro
    intro_boom_played = False
    intro_t = 0.0
    run_card_t = 0.0 if args.run_card else -1.0
    run_card_shown = False
    unease = UneaseDirector()
    roamer_dir = RoamerDirector()
    roamer_dir.reset_biome(renderer.biome_id, scatter=renderer.scatter)

    # First-sight Sarah whispered reactions + temporary subtle cinematic zoom (100% player free will preserved!)
    sarah_rng = random.Random(40931)
    sarah_short_queue = ['oh_shit', 'fuck', 'what', 'kidding']
    sarah_rng.shuffle(sarah_short_queue)
    sarah_cooldown_until = 0.0
    sarah_scissors_until = 0.0
    sarah_sees_me_until = 0.0
    sarah_red_periph_spoken = False   # Strictly ONLY the first time a Red Tree enters peripheral view!
    sarah_red_look_spoken = False
    sarah_dark_get_away_spoken = False
    sarah_dark_fucked_spoken = False
    sarah_dark_get_away_at = -999.0
    dark_first_enemy_zoom_done = False
    sarah_seen_until: dict[int, float] = {}
    sarah_gaze_hold: dict[int, float] = {}
    sarah_lines_triggered: list[str] = []
    zoom_t = -1.0
    zoom_dur = 2.2
    zoom_peak = 0.0
    zoom_max_seen = 0.0

    def trigger_cinematic_zoom(peak: float, dur: float):
        nonlocal zoom_t, zoom_dur, zoom_peak
        if zoom_t < 0.0 or peak >= zoom_peak * 0.95:
            zoom_t = 0.0
            zoom_dur = dur
            zoom_peak = peak

    def has_clear_line_of_sight(p_cam: np.ndarray, p_tgt: np.ndarray) -> bool:
        """Return False if any tree trunk or boulder sits directly on the XZ segment between camera & enemy."""
        bdata = renderer.scatter.data.get(renderer.biome_id, {})
        ax, az = float(p_cam[0]), float(p_cam[2])
        bx, bz = float(p_tgt[0]), float(p_tgt[2])
        dx, dz = bx - ax, bz - az
        seg_len = math.hypot(dx, dz)
        if seg_len < 1.2:
            return True
        ux, uz = dx / seg_len, dz / seg_len
        for kname, r_mul in (('spruce', 0.42), ('pine', 0.40), ('rock', 0.65), ('crag', 0.85)):
            arr = bdata.get(kname)
            if arr is None or len(arr) == 0:
                continue
            ox = arr[:, 0] - ax
            oz = arr[:, 2] - az
            proj = ox * ux + oz * uz
            in_seg = (proj > 0.8) & (proj < seg_len - 0.8)
            if not np.any(in_seg):
                continue
            perp2 = (ox[in_seg] - proj[in_seg] * ux) ** 2 + (oz[in_seg] - proj[in_seg] * uz) ** 2
            rads = np.clip(arr[in_seg, 3], 0.5, 2.5) * r_mul
            if np.any(perp2 < rads * rads):
                return False
        return True

    # Optional visual QA flag: stage the Scissor creature 6.8 m directly ahead facing the player!
    if args.inspect_scissors:
        for rm in roamer_dir.roamers:
            if rm.archetype == 'scissors':
                sx_r = float(pos[0]) + math.sin(yaw) * 6.8
                sz_r = float(pos[2]) + math.cos(yaw) * 6.8
                sy_r = float(renderer.ground(sx_r, sz_r))
                rm.pos = np.array([sx_r, sy_r, sz_r], dtype=float)
                rm.yaw = math.atan2(float(pos[0]) - sx_r, float(pos[2]) - sz_r) + 0.32
                rm.pause_left = 12.0
                rm.walk_amp = 0.35
                break

    def switch_biome(new_biome: int):
        nonlocal yaw, pitch, distance, notice, notice_until, jump_y, jump_vy, jump_buf_t, land_dip, land_dip_v, eye_ground_y, run_card_t
        nonlocal sarah_cooldown_until, sarah_scissors_until, sarah_sees_me_until, zoom_t, panic_breath
        nonlocal sarah_red_look_spoken, sarah_dark_get_away_spoken, sarah_dark_fucked_spoken, sarah_dark_get_away_at, dark_first_enemy_zoom_done
        new_biome = int(new_biome) % len(BIOME_LABELS)
        if new_biome == renderer.biome_id:
            return
        renderer.biome_id = new_biome
        run_card_t = -1.0
        zoom_t = -1.0
        panic_breath = 0.0
        sarah_cooldown_until = elapsed + 3.0
        sarah_scissors_until = 0.0
        sarah_sees_me_until = 0.0
        sarah_red_look_spoken = False
        sarah_dark_get_away_spoken = False
        sarah_dark_fucked_spoken = False
        sarah_dark_get_away_at = -999.0
        dark_first_enemy_zoom_done = False
        sarah_seen_until.clear()
        sarah_gaze_hold.clear()
        unease.reset_biome()
        roamer_dir.reset_biome(new_biome, scatter=renderer.scatter)
        soundscape.reset_biome()
        bx, bz, byaw, bpitch = spawn_view(new_biome)
        pos[0] = bx
        pos[2] = bz
        eye_ground_y = renderer.ground(bx, bz)
        pos[1] = 1.68 + eye_ground_y
        yaw = byaw
        pitch = bpitch
        velocity[:] = 0
        jump_y = 0.0
        jump_vy = 0.0
        jump_buf_t = 0.0
        land_dip = 0.0
        land_dip_v = 0.0
        distance = 0.
        assist.cancel()
        renderer.footprints.height[:] = 0
        renderer.footprints.decay = 1.0
        renderer.footprints.center[:] = (bx, bz)
        renderer.footprints.dirty = True
        renderer.particles.biome_id = new_biome
        renderer.particles.reset(pos)
        notice = BIOME_LABELS[new_biome]
        notice_until = elapsed + 2.5
        ui.revision += 1

    def pointer_capture(value):
        nonlocal captured, look_dx, look_dy
        if not value:
            assist.cancel()
        captured = bool(value and not args.hidden)
        pygame.event.set_grab(captured)
        pygame.mouse.set_visible(not captured)
        _set_sdl_relative_mouse(captured)
        pygame.mouse.get_rel()
        look_dx = 0.0
        look_dy = 0.0
        velocity[:] = 0

    def persist():
        nonlocal notice, notice_until
        if not args.smoke or args.settings:
            if not preferences.save(settings_path, prefs):
                notice = 'Settings could not be saved.'
                notice_until = elapsed + 4

    def fullscreen():
        nonlocal windowed
        windowed = not windowed
        newsize = (1280, 800) if windowed else desktop
        pygame.display.set_mode(
            newsize,
            pygame.OPENGL | pygame.DOUBLEBUF | hidden_flag | (pygame.RESIZABLE if windowed else pygame.FULLSCREEN),
            vsync=0 if args.hidden else 1,
        )
        renderer.resize(newsize)
        _set_sdl_relative_mouse(captured)
        ui.revision += 1

    def action(result):
        nonlocal running, notice, notice_until, quality_hold
        if not result:
            return
        kind, value = result
        ui_actions.append({'time': round(elapsed, 2), 'action': kind, 'value': value})
        if kind == 'state':
            cycle.select(value)
            soundscape.play_ui('click', muted=muted)
        elif kind == 'biome':
            switch_biome(value)
            soundscape.play_ui('click', muted=muted)
        elif kind == 'expand':
            ui.collapsed = False
            ui.open = True
            pointer_capture(False)
            soundscape.play_ui('toggle', muted=muted)
        elif kind == 'resume':
            ui.open = False
            pointer_capture(True)
        elif kind == 'quit':
            running = False
        elif kind == 'fullscreen':
            fullscreen()
        elif kind == 'setting':
            key, value = value
            prefs[key] = value
            if key == 'pixels':
                renderer.pixel_size = value
                renderer.resize(renderer.size)
                notice = f'Pixel grid: {value}x{value}'
                notice_until = elapsed + 2.0
            elif key == 'dither':
                renderer.dither_level = value
                d_name, d_val = DITHER_MODES[value]
                notice = f'Dither: {d_name}' if value == 0 else f'Dither: {d_name} ({int(d_val)})'
                notice_until = elapsed + 2.0
            elif key == 'scale':
                renderer.resize(renderer.size, value)
                quality_hold = elapsed + 30
            elif key == 'piano':
                soundscape.piano_enabled = value
                notice = 'Piano on' if value else 'Piano off'
                notice_until = elapsed + 2.0
            elif key == 'monsters':
                enabled = bool(value)
                prefs['monsters'] = enabled
                soundscape.play_ui('toggle', muted=muted)
                if enabled:
                    roamer_dir.reset_biome(renderer.biome_id, scatter=renderer.scatter)
                    notice = 'Monsters on'
                else:
                    roamer_dir.pending_steps.clear()
                    roamer_dir.pending_shears.clear()
                    roamer_dir.pending_chatter.clear()
                    roamer_dir.active_stalker_near = False
                    roamer_dir.nearest_dist = 999.0
                    unease.figure_inst = None
                    unease.figure_pos = None
                    unease.figure_stare_t = 0.0
                    unease.figure_life = 0.0
                    sarah_gaze_hold.clear()
                    soundscape.stop_monster_audio()
                    notice = 'Monsters off'
                notice_until = elapsed + 2.0
            persist()
        ui.revision += 1

    if sys.platform == 'win32':
        try:
            ctypes.windll.winmm.timeBeginPeriod(1)
            atexit.register(ctypes.windll.winmm.timeEndPeriod, 1)
        except Exception:
            pass

    while running:
        now = clock.perf_counter()
        dt = min(.05, now - last)
        last = now
        elapsed = now - start

        while scripted and elapsed >= scripted[0]['at']:
            e = scripted.pop(0)
            if 'key' in e:
                pygame.event.post(pygame.event.Event(
                    pygame.KEYUP if e.get('up', False) else pygame.KEYDOWN,
                    key=pygame.key.key_code(e['key']),
                    mod=e.get('mod', 0),
                ))
            elif 'click' in e:
                pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=tuple(e['click'])))
                pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=tuple(e['click'])))
            elif 'focus' in e:
                pygame.event.post(pygame.event.Event(pygame.WINDOWFOCUSGAINED if e['focus'] else pygame.WINDOWFOCUSLOST))

        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key in (pygame.K_w, pygame.K_a, pygame.K_s, pygame.K_d):
                    assist.cancel()
                input_events.append({'time': round(elapsed, 2), 'key': pygame.key.name(e.key)})
                if e.key in (pygame.K_ESCAPE, pygame.K_TAB):
                    ui.toggle_open()
                    pointer_capture(not ui.open)
                    soundscape.play_ui('toggle', muted=muted)
                elif e.key in (pygame.K_LCTRL, pygame.K_RCTRL) and not getattr(e, 'repeat', False):
                    was_open = ui.open
                    ui.toggle_minimize()
                    if was_open and not ui.open:
                        pointer_capture(True)
                    soundscape.play_ui('toggle', muted=muted)
                elif e.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5, pygame.K_6):
                    action(('state', e.key - pygame.K_1))
                elif e.key == pygame.K_t:
                    action(('state', (cycle.index + 1) % len(WEATHER_PRESETS)))
                elif e.key in (pygame.K_F5, pygame.K_F6, pygame.K_F7, pygame.K_F8):
                    action(('biome', e.key - pygame.K_F5))
                elif e.key == pygame.K_g:
                    action(('biome', (renderer.biome_id + 1) % len(BIOME_LABELS)))
                elif e.key == pygame.K_m:
                    muted = not muted
                    notice = 'Sound muted' if muted else 'Sound on'
                    notice_until = elapsed + 2
                elif e.key == pygame.K_p:
                    action(('setting', ('piano', not prefs['piano'])))
                elif e.key == pygame.K_b:
                    action(('setting', ('sway', not prefs['sway'])))
                elif e.key == pygame.K_h and not getattr(e, 'repeat', False):
                    action(('setting', ('monsters', not bool(prefs.get('monsters', False)))))
                elif e.key == pygame.K_F2:
                    action(('setting', ('pixels', {3: 2, 2: 1, 1: 3}[renderer.pixel_size])))
                elif e.key == pygame.K_F3:
                    action(('setting', ('scale', next((s for s in (.5, .75, 1.) if s > renderer.scale + .01), 0.5))))
                elif e.key == pygame.K_F4:
                    notice = 'Dither: Constant (14)'
                    notice_until = elapsed + 1.8
                elif e.key == pygame.K_F11:
                    fullscreen()
                elif e.key == pygame.K_SPACE and not ui.open and active and not getattr(e, 'repeat', False):
                    jump_buf_t = 0.11
                elif e.key == pygame.K_q and not ui.open and active and not getattr(e, 'repeat', False):
                    pointer_capture(True)
                    assist.toggle()
                elif e.key == pygame.K_F12:
                    pending_photo = True
                elif ui.open:
                    action(ui.handle(e, renderer.size, cycle, prefs, soundscape, renderer.biome_id))
            elif e.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP, pygame.MOUSEMOTION, pygame.MOUSEWHEEL):
                if e.type == pygame.MOUSEMOTION and captured and not ui.open:
                    rx, ry = e.rel
                    if abs(rx) < 350 and abs(ry) < 350:
                        look_dx += rx
                        look_dy += ry
                if ui.open:
                    if e.type == pygame.MOUSEMOTION:
                        h_idx = ui.hovered_index(renderer.size)
                        if h_idx != last_ui_hover and h_idx >= 0:
                            soundscape.play_ui('hover', muted=muted)
                        last_ui_hover = h_idx
                    action(ui.handle(e, renderer.size, cycle, prefs, soundscape, renderer.biome_id))
                elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and not captured:
                    if control_rect(renderer.size, collapsed=ui.collapsed).collidepoint(e.pos):
                        if ui.collapsed:
                            action(('expand', None))
                        else:
                            ui.open = True
                            action(ui.handle(e, renderer.size, cycle, prefs, soundscape, renderer.biome_id))
                            pointer_capture(False)
                    else:
                        pointer_capture(True)
            elif e.type == pygame.WINDOWFOCUSLOST:
                if args.hidden and not args.event_script:
                    continue
                active = False
                pointer_capture(False)
                soundscape.pause(True)
            elif e.type == pygame.WINDOWFOCUSGAINED:
                active = True
                if captured:
                    _set_sdl_relative_mouse(True)
                soundscape.pause(False)
            elif e.type == pygame.VIDEORESIZE and windowed:
                newsize = (max(640, e.w), max(480, e.h))
                if newsize != (e.w, e.h):
                    pygame.display.set_mode(
                        newsize,
                        pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE | hidden_flag,
                        vsync=0 if args.hidden else 1,
                    )
                renderer.resize(newsize)
                ui.revision += 1

        if not running:
            break

        sim_dt = dt if active else 0.
        t += sim_dt
        cycle.update(sim_dt)

        keys = pygame.key.get_pressed()
        moving = active and (captured or bool(args.hidden and args.event_script)) and not ui.open
        if moving:
            factor = .0018 * prefs['sensitivity']
            yaw += look_dx * factor
            pitch = max(-1.42, min(1.42, pitch - look_dy * factor))
            yaw += (keys[pygame.K_RIGHT] - keys[pygame.K_LEFT]) * dt * .8
            pitch = max(-1.42, min(1.42, pitch + (keys[pygame.K_UP] - keys[pygame.K_DOWN]) * dt * .6))
        look_dx = 0.0
        look_dy = 0.0

        forward_in = float(keys[pygame.K_w] - keys[pygame.K_s]) if moving else 0.
        side_in = float(keys[pygame.K_d] - keys[pygame.K_a]) if moving else 0.
        if assist.active and moving and not (forward_in or side_in):
            forward_in = 1.
        target_speed = 6.2 if moving and keys[pygame.K_LSHIFT] else 1.85
        if moving and keys[pygame.K_c]:
            target_speed = .65
        if args.tour and active and not ui.open:
            forward_in = 1.
            yaw = (syaw if args.yaw is None else args.yaw) + math.sin(elapsed * .14) * .28

        desired = np.array([
            math.sin(yaw) * forward_in + math.cos(yaw) * side_in,
            math.cos(yaw) * forward_in - math.sin(yaw) * side_in,
        ])
        norm = np.linalg.norm(desired)
        if norm > 0:
            desired *= target_speed / norm
        velocity += (desired - velocity) * (1. - math.exp(-dt * 7.5))
        if ui.open or not active:
            velocity[:] = 0

        before = pos.copy()
        pos[[0, 2]] += velocity * sim_dt
        # Keep player within explorable 620 m basin before the steep encircling alpine peaks
        rad_dist = math.hypot(float(pos[0]), float(pos[2]))
        if rad_dist > 580.0:
            pos[0] *= 580.0 / rad_dist
            pos[2] *= 580.0 / rad_dist

        pos[:], canopy, hit_prop = renderer.scatter.canopy_and_collide(renderer.biome_id, pos, jump_y=jump_y)
        pos[:], hit_wall = resolve_outpost_collision(pos, renderer.biome_id)
        ground_y = renderer.ground(float(pos[0]), float(pos[2]))

        # Grounded jump gravity + coyote time + 110ms jump input buffer + smooth step interpolation
        grounded = (jump_y <= 0.001) and (jump_vy <= 0.0)
        if grounded:
            coyote_t = 0.09
            eye_ground_y += (ground_y - eye_ground_y) * (1.0 - math.exp(-sim_dt * 18.0))
        else:
            coyote_t = max(0.0, coyote_t - sim_dt)
            eye_ground_y = ground_y
        if jump_buf_t > 0.0:
            if coyote_t > 0.0 and not ui.open and active:
                jump_vy = 5.5
                coyote_t = 0.0
                jump_buf_t = 0.0
                eye_ground_y = ground_y
                exertion = min(1.0, exertion + 0.28)
                surf_j = surface_kind(float(pos[0]), float(pos[2]), renderer.biome_id)
                soundscape.jump(pos, surface=surf_j, muted=muted, active=active)
            else:
                jump_buf_t = max(0.0, jump_buf_t - sim_dt)
        if jump_y > 0.0 or jump_vy > 0.0:
            jump_vy -= 17.5 * sim_dt
            jump_y += jump_vy * sim_dt
            if jump_y <= 0.0:
                impact = abs(jump_vy)
                jump_y = 0.0
                jump_vy = 0.0
                land_dip_v = -min(1.8, impact * 0.24)
                exertion = min(1.0, exertion + 0.14)
                surf_l = surface_kind(float(pos[0]), float(pos[2]), renderer.biome_id)
                sh_l = shelter_factor(float(pos[0]), ground_y + 1.68, float(pos[2]), renderer.biome_id, canopy)
                soundscape.land(pos, impact, surface=surf_l, rain=cycle.rain * (1. - sh_l * .82), muted=muted, active=active)
                if surf_l == 'snow':
                    soft_l = snow_softness(float(pos[0]), float(pos[2]))
                    renderer.footprints.stamp(float(pos[0]), float(pos[2]), yaw, 0, soft_l)
                    renderer.footprints.stamp(float(pos[0]), float(pos[2]), yaw, 1, soft_l)
        land_dip_v += (-44.0 * land_dip - 11.5 * land_dip_v) * sim_dt
        land_dip = max(-0.22, min(0.06, land_dip + land_dip_v * sim_dt))
        airborne = jump_y > 0.02

        travelled = float(np.linalg.norm((pos - before)[[0, 2]]))
        speed = travelled / max(dt, .0001)
        assist.check(
            sim_dt, speed,
            manual=bool(keys[pygame.K_w] or keys[pygame.K_a] or keys[pygame.K_s] or keys[pygame.K_d]),
            allowed=moving,
            blocked=hit_wall,
        )

        if not airborne:
            distance += travelled
            phase += travelled / .76 * math.pi

        g, wind = cycle.sample_wind(t, weather)
        sun, daylight, _ = cycle.sun_vector
        air = WinterAir.sample(t, g, cycle.storm, 0. if daylight > 0.3 else 1440.)
        sh = shelter_factor(float(pos[0]), ground_y + 1.68 + jump_y, float(pos[2]), renderer.biome_id, canopy)

        bob = (0.0 if airborne else min(1., speed) * (.013 * math.cos(phase * 2))) if prefs['sway'] else 0.
        pos[1] = 1.68 + eye_ground_y + jump_y + land_dip + bob
        roll = (0.0 if airborne else .0022 * math.sin(phase) * min(1, speed)) if prefs['sway'] else 0.
        basis = camera_basis(yaw, pitch, roll)
        wind_travel += sim_dt * wind

        monsters_on = bool(prefs.get('monsters', False))
        # Subtle always-active atmospheric winter unease director (pauses stare timers cleanly while Tab menu is open)
        unease_ev = unease.update(
            sim_dt, pos, basis[:, 2], speed, renderer.biome_id, cycle, daylight,
            paused=ui.open, stalker_active_near=(roamer_dir.active_stalker_near if monsters_on else False),
            monsters_enabled=monsters_on,
        )
        while unease.pending_stamps:
            fx_s, fz_s, fy_s, foot_s, soft_s = unease.pending_stamps.pop(0)
            renderer.footprints.stamp(fx_s, fz_s, fy_s, foot_s, soft_s)
        if unease_ev['phantom_step'] is not None:
            soundscape.play_phantom_step(unease_ev['phantom_step'], muted=muted, active=active)
        if unease_ev['horror_swell'] is not None:
            soundscape.play_horror_swell(unease_ev['horror_swell'], muted=muted, active=active, env_gain=prefs['structures'])
        if monsters_on and unease_ev['creature'] is not None:
            soundscape.play_creature(renderer.biome_id, unease_ev['creature'], muted=muted, active=active, env_gain=prefs['structures'])
        if unease_ev.get('red_tree_tremor') is not None:
            soundscape.play_redtree_anomaly(unease_ev['red_tree_tremor'], kind='tremor', muted=muted, active=active)
        if unease_ev.get('red_tree_sink') is not None:
            soundscape.play_redtree_anomaly(unease_ev['red_tree_sink'], kind='sink', muted=muted, active=active)
        if monsters_on and unease_ev.get('red_mode_locked'):
            # Probabilistic monster growl on Red Mode activation — NEVER always (~62%), and NEVER when night Run card fires!
            if not unease_ev.get('is_aurora_night') and sarah_rng.random() < 0.62:
                soundscape.play_redmode_growl(muted=muted, active=active)
        if unease_ev.get('run_card') and run_card_t < 0.0:
            # Night-only 'Run' slam: deep 43-54 Hz sub-bass drop + full 8.39s woman's warning!
            run_card_t = 0.0
            soundscape.play_run_event(muted=muted, master=prefs['master'])

        red_dark_val = max(float(unease.red_tree_dark), float(args.red_dark))
        dark_mode_converge = bool(unease.red_tree_active or args.dark_converge or red_dark_val >= 0.45)

        if monsters_on:
            roamer_dir.update(
                sim_dt, pos, renderer.biome_id, renderer.ground,
                scatter=renderer.scatter, dark_mode=dark_mode_converge, player_yaw=yaw,
                player_forward=basis[:, 2], player_speed=speed,
                weather_cover=max(float(cycle.rain), float(cycle.whiteout) * 0.90),
            )
            # Emit real stride-synced 3D snow footsteps (883836), Scissor metallic shear snaps & skeletal teeth chatter!
            while roamer_dir.pending_steps:
                st_pos, st_arch = roamer_dir.pending_steps.pop(0)
                soundscape.play_roamer_step(st_pos, player_pos=pos, archetype=st_arch, rain=cycle.rain, muted=muted, active=active)
            while roamer_dir.pending_shears:
                sh_pos, sh_dram = roamer_dir.pending_shears.pop(0)
                soundscape.play_scissor_shear(sh_pos, muted=muted, active=active, dramatic=sh_dram)
            while roamer_dir.pending_chatter:
                ch_pos, ch_arch = roamer_dir.pending_chatter.pop(0)
                soundscape.play_teeth_chatter(ch_pos, archetype=ch_arch, muted=muted, active=active)
        else:
            roamer_dir.active_stalker_near = False
            roamer_dir.nearest_dist = 999.0

        # Exertion + Dark Mode approaching-creature breathing cadence (WSOLA pitch-preserved fast breath -> ZERO chipmunk!)
        if speed > 3.6:
            exertion = min(1.0, exertion + sim_dt * 0.20)
        elif speed > 0.6:
            exertion += (0.18 - exertion) * min(1.0, sim_dt * 0.45)
        else:
            exertion = max(0.0, exertion - sim_dt * 0.14)

        if dark_mode_converge and monsters_on:
            closeness = max(0.0, min(1.0, 1.0 - (float(roamer_dir.nearest_dist) - 4.0) / 42.0))
            panic_target = max(0.62, closeness)
        elif dark_mode_converge:
            panic_target = 0.28
        else:
            panic_target = 0.0
        panic_breath += (panic_target - panic_breath) * min(1.0, sim_dt * (1.8 if panic_target > panic_breath else 0.55))

        use_fast_breath = panic_breath > 0.35
        breath_stress = max(exertion, panic_breath)
        breath_period = max(1.55, 4.4 - exertion * 1.95 - panic_breath * 2.55)
        breath_clock = (breath_clock + sim_dt / breath_period) % 1.0
        if breath_clock < 0.42:
            if breath_state != 'in':
                breath_state = 'in'
                if elapsed > 1.2:
                    soundscape.breath_cue('in', breath_stress, fast=use_fast_breath, muted=muted, active=active)
            breath = 0.0
            breath_phase = 0.0
        elif breath_clock < 0.92:
            if breath_state != 'out':
                breath_state = 'out'
                if elapsed > 1.2:
                    soundscape.breath_cue('out', breath_stress, fast=use_fast_breath, muted=muted, active=active)
            ex_u = (breath_clock - 0.42) / 0.50
            breath = (0.58 + 0.48 * breath_stress) * (math.sin(ex_u * math.pi) ** 1.45)
            breath_phase = ex_u
        else:
            breath = 0.0
            breath_phase = 0.0

        # Sarah's 10 protagonist dialogue triggers & ONCE-per-Dark-Mode first-close-enemy zoom + boom!
        # Rules:
        #   - Outside Red/Dark Mode -> ONLY Red Tree lines (red_tree, what_soft), ZERO zoom & ZERO boom!
        #   - Inside Red/Dark Mode  -> Zoom + 808 boom fires STRICTLY ONCE on the FIRST close unobstructed enemy
        #     seen in the dark (<= 13.5m, clear sightline); creature/panic lines stay vocal-clear without spam!
        if active and not ui.open and elapsed > (0.6 if args.inspect_scissors else 2.2):
            if dark_mode_converge:
                if monsters_on:
                    # A. Red Tree Dark Mode close sightings (unobstructed <= 13.5m inside green vision aura!)
                    sight_max = 13.5
                    cam_fwd = basis[:, 2]
                    first_close_idx = -1
                    seen_scissors_idx = -1
                    seen_staring_idx = -1
                    seen_other_idx = -1
                    for r_idx, rm in enumerate(roamer_dir.roamers):
                        aim_h = (1.65 if rm.archetype == 'scissors' else 1.38) * rm.scale
                        to_rm = np.array([
                            float(rm.pos[0]) - float(pos[0]),
                            (float(rm.pos[1]) + aim_h) - float(pos[1]),
                            float(rm.pos[2]) - float(pos[2]),
                        ], dtype=float)
                        rdist = float(np.linalg.norm(to_rm))
                        in_sight = (
                            (1.5 <= rdist <= sight_max)
                            and (float(np.dot(to_rm / max(rdist, 1e-4), cam_fwd)) > 0.86)
                            and has_clear_line_of_sight(pos, rm.pos)
                        )
                        if in_sight:
                            sarah_gaze_hold[r_idx] = sarah_gaze_hold.get(r_idx, 0.0) + sim_dt
                            if sarah_gaze_hold[r_idx] >= 0.10:
                                if first_close_idx < 0:
                                    first_close_idx = r_idx
                                if rm.archetype == 'scissors':
                                    seen_scissors_idx = r_idx
                                elif rm.staring > 0.70 and seen_staring_idx < 0:
                                    seen_staring_idx = r_idx
                                elif seen_other_idx < 0:
                                    seen_other_idx = r_idx
                        else:
                            sarah_gaze_hold[r_idx] = max(0.0, sarah_gaze_hold.get(r_idx, 0.0) - sim_dt * 2.5)

                    # ONCE per Dark Mode encounter: zoom + heavy 808 boom strictly on the FIRST close enemy seen in the dark!
                    if first_close_idx >= 0 and not dark_first_enemy_zoom_done:
                        dark_first_enemy_zoom_done = True
                        rm0 = roamer_dir.roamers[first_close_idx]
                        sub_v = 2 if rm0.archetype == 'scissors' else (1 if rm0.archetype == 'monster' else 0)
                        soundscape.play_stalker_sub(variant=sub_v, gain=0.94, muted=muted, active=active)
                        trigger_cinematic_zoom(0.145, 3.0)

                    # B. Panic & encirclement lines (NO extra zoom/boom spam — clean emotional reactions!)
                    close_count = sum(
                        1 for rm in roamer_dir.roamers
                        if math.hypot(float(rm.pos[0]) - float(pos[0]), float(rm.pos[2]) - float(pos[2])) <= 6.8
                    )
                    if not sarah_dark_get_away_spoken and roamer_dir.nearest_dist <= 7.4 and not soundscape.is_run_voice_playing():
                        if soundscape.play_sarah_voice('get_away', muted=muted, active=active, priority=True):
                            sarah_lines_triggered.append('get_away')
                            sarah_dark_get_away_spoken = True
                            sarah_dark_get_away_at = elapsed
                            sarah_cooldown_until = elapsed + 7.5
                    elif (
                        sarah_dark_get_away_spoken
                        and not sarah_dark_fucked_spoken
                        and close_count >= 2
                        and (elapsed - sarah_dark_get_away_at) >= 5.2
                        and not soundscape.is_sarah_playing()
                        and not soundscape.is_run_voice_playing()
                    ):
                        if soundscape.play_sarah_voice('im_fucked', muted=muted, active=active, priority=True):
                            sarah_lines_triggered.append('im_fucked')
                            sarah_dark_fucked_spoken = True
                            sarah_cooldown_until = elapsed + 11.0
                    elif seen_scissors_idx >= 0 and elapsed >= sarah_scissors_until and not soundscape.is_sarah_playing() and not soundscape.is_run_voice_playing():
                        if soundscape.play_sarah_voice('what_is_that', muted=muted, active=active):
                            sarah_lines_triggered.append('what_is_that')
                            sarah_scissors_until = elapsed + 75.0
                            sarah_cooldown_until = elapsed + 14.0
                            sarah_seen_until[seen_scissors_idx] = elapsed + 65.0
                    elif seen_staring_idx >= 0 and elapsed >= sarah_sees_me_until and elapsed >= sarah_cooldown_until and not soundscape.is_sarah_playing() and not soundscape.is_run_voice_playing():
                        if soundscape.play_sarah_voice('sees_me', muted=muted, active=active):
                            sarah_lines_triggered.append('sees_me')
                            sarah_sees_me_until = elapsed + 95.0
                            sarah_cooldown_until = elapsed + 16.0
                            sarah_seen_until[seen_staring_idx] = elapsed + 65.0
                    elif (seen_other_idx >= 0 or seen_staring_idx >= 0) and elapsed >= sarah_cooldown_until and not soundscape.is_sarah_playing() and not soundscape.is_run_voice_playing():
                        pick_idx = seen_other_idx if seen_other_idx >= 0 else seen_staring_idx
                        if elapsed >= sarah_seen_until.get(pick_idx, 0.0):
                            if not sarah_short_queue:
                                sarah_short_queue = ['oh_shit', 'fuck', 'what', 'kidding']
                                sarah_rng.shuffle(sarah_short_queue)
                            vkey = sarah_short_queue.pop(0)
                            if soundscape.play_sarah_voice(vkey, muted=muted, active=active):
                                sarah_lines_triggered.append(vkey)
                                sarah_cooldown_until = elapsed + 11.5
                                sarah_seen_until[pick_idx] = elapsed + 48.0
            else:
                # Reset Dark Mode speech & first-enemy zoom flags cleanly when back in normal world
                sarah_dark_get_away_spoken = False
                sarah_dark_fucked_spoken = False
                dark_first_enemy_zoom_done = False

                # First-ever peripheral glimpse of a Red Tree -> "...what's with that tree?" (ZERO zoom/boom!)
                if not sarah_red_periph_spoken and unease.red_tree_periph and not soundscape.is_sarah_playing():
                    if soundscape.play_sarah_voice('red_tree', muted=muted, active=active):
                        sarah_lines_triggered.append('red_tree')
                        sarah_red_periph_spoken = True
                        sarah_cooldown_until = max(sarah_cooldown_until, elapsed + 4.5)

                # Starting to look directly at the Red Tree (before 3.4s Dark Mode lock-in) -> "...what?" (ZERO zoom/boom!)
                if (
                    not sarah_red_look_spoken
                    and unease.red_tree_stare >= 0.45
                    and not unease.red_tree_active
                    and not soundscape.is_sarah_playing()
                ):
                    if soundscape.play_sarah_voice('what_soft', muted=muted, active=active):
                        sarah_lines_triggered.append('what_soft')
                        sarah_red_look_spoken = True
                        sarah_cooldown_until = max(sarah_cooldown_until, elapsed + 5.5)

        # Smooth temporary cinematic focal-length zoom (never restricts mouse look or movement!)
        cur_zoom = 0.0
        if zoom_t >= 0.0:
            zoom_t += sim_dt
            if zoom_t >= zoom_dur:
                zoom_t = -1.0
            else:
                u_z = zoom_t / zoom_dur
                # Smooth cinematic ease-in (first 16%), tense linger (next 32%), gentle ease-back (final 52%)
                if u_z < 0.16:
                    f_z = u_z / 0.16
                    cur_zoom = zoom_peak * (f_z * f_z * (3.0 - 2.0 * f_z))
                elif u_z < 0.48:
                    cur_zoom = zoom_peak
                else:
                    f_z = (u_z - 0.48) / 0.52
                    cur_zoom = zoom_peak * (1.0 - f_z * f_z * (3.0 - 2.0 * f_z))
                zoom_max_seen = max(zoom_max_seen, cur_zoom)
        tan_half_fov = 0.63 / (1.0 + cur_zoom)

        nearest_trees = renderer.scatter.nearest_trees(renderer.biome_id, pos, k=2)
        quiet_snow = cycle.calm_override * cycle.snowfall
        soundscape.update(
            sim_dt, t, pos, basis, velocity, speed, renderer.biome_id, g, wind,
            cycle.rain, canopy, sh, prefs['master'], prefs['wind'], prefs['music'], prefs['structures'],
            active, muted, quiet_snow=quiet_snow, ice_fog=cycle.ice_fog,
            snow_cold=cycle.snow_temp_cold, nearest_trees=nearest_trees,
            aurora=cycle.aurora, overcast=cycle.overcast,
            monolith_pos=unease.monolith_pos, monolith_strength=unease.monolith_strength,
            red_tree_dark=red_dark_val, red_tree_track=unease.red_tree_track,
            red_tree_near=unease.red_tree_near,
            roamers=(roamer_dir.roamers if monsters_on else None),
            dark_mode_converge=(dark_mode_converge if monsters_on else False),
            whiteout=cycle.whiteout, red_tree_stare=min(1.0, unease.red_tree_stare / 3.4),
        )

        if distance >= .76 and active and not ui.open and not airborne:
            distance %= .76
            surf = surface_kind(float(pos[0]), float(pos[2]), renderer.biome_id)
            softness = snow_softness(float(pos[0]), float(pos[2]))
            soundscape.step(
                pos, basis[:, 0], speed, softness, surface=surf, cold=cycle.snow_temp_cold,
                rain=cycle.rain * (1. - sh * .82), muted=muted, active=active, master=prefs['master'],
            )
            if surf == 'snow':
                renderer.footprints.stamp(float(pos[0]), float(pos[2]), yaw, renderer.footprints.count % 2, softness)

        extra_props = {}
        if monsters_on and unease.figure_inst is not None:
            extra_props['figure'] = unease.figure_inst
        if unease.monolith_inst is not None:
            extra_props['monolith'] = unease.monolith_inst

        # First-person look-down goth girl body (smooth pitch-aware offset keeps near-plane cleanly clear of chest!)
        back_off = 0.23 + max(0.0, -pitch) * 0.10
        body_pos = (
            float(pos[0]) - math.sin(yaw) * back_off,
            float(eye_ground_y + jump_y + land_dip * 0.4 - 0.02),
            float(pos[2]) - math.cos(yaw) * back_off,
        )
        body_amp = min(1.0, speed / 2.0)
        body_sprint = max(0.0, min(1.0, (speed - 2.3) / 3.5))
        body_air = min(1.0, jump_y / 0.45) if airborne else 0.0
        player_body = (body_pos, yaw, phase, body_amp, body_sprint, body_air)

        renderer.exposure = prefs['exposure']
        with queries[frame_number % 4]:
            renderer.draw(
                pos, basis, t, g, wind_travel, breath, sim_dt, cycle, air, wind,
                breath_phase=breath_phase, shelter_mask=sh, lantern_mul=unease.lantern_mul,
                extra_props=extra_props, red_tree_dark=red_dark_val,
                player_body=player_body, roamers=(roamer_dir.roamers if monsters_on else None),
                tan_half_fov=tan_half_fov,
                red_tree_shake=float(unease.red_tree_shake),
                red_tree_sink=float(unease.red_tree_sink),
            )
        if elapsed > 1 and frame_number >= 2:
            render_times.append(queries[(frame_number - 2) % 4].elapsed / 1e6)
        frame_number += 1

        if pending_photo:
            pending_photo = False
            try:
                folder = Path(args.photo_dir) if args.photo_dir else HOME / 'Screenshots'
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / f'Snow-{clock.strftime("%Y%m%d-%H%M%S")}-{clock.time_ns() % 1000000000:09d}.png'
                renderer.screenshot(path)
                photos.append(str(path))
                notice = 'Photograph saved.'
            except OSError:
                notice = 'Could not save photograph.'
            notice_until = elapsed + 3.5

        if not args.no_ui:
            # Fade the minimal corner pill nearly invisible in Red Tree Dark Mode until Tab/Ctrl opens it!
            hud_alpha = 1.0 if (ui.open or elapsed < notice_until) else max(0.06, 1.0 - red_dark_val * 0.94)
            renderer.interface(
                ui, cycle, prefs, soundscape,
                notice if elapsed < notice_until else '',
                renderer.biome_id,
                hud_alpha=hud_alpha,
            )

        # Screen-locked SUPERHOT-style TAIGA boot slam (stays centered & 100% crisp even as you turn!)
        if intro_enabled and frame_number > 1:
            intro_t += sim_dt
            if 1.15 <= intro_t < 2.78:
                if not intro_boom_played:
                    intro_boom_played = True
                    soundscape.play_title_boom(muted=muted, master=prefs['master'])
                it = intro_t - 1.15
                if it < 0.065:
                    f = it / 0.065
                    t_alpha = f
                    t_scale = 1.08 - 0.08 * (f * f * (3.0 - 2.0 * f))
                elif it < 1.33:
                    t_alpha = 1.0
                    t_scale = 1.0
                else:
                    f = min(1.0, (it - 1.33) / 0.30)
                    t_alpha = 1.0 - f * f
                    t_scale = 1.0 + 0.015 * f
                renderer.draw_title(t_alpha, t_scale, kind='taiga')

        # Night-only Red Tree Dark Mode 'Run' card (Pocket-style wordmark + deep sub-bass drop + woman's warning!)
        if run_card_t >= 0.0:
            if not args.run_card:
                run_card_t += sim_dt
            else:
                run_card_t = 0.50  # Hold crisp mid-slam for visual QA capture
            if run_card_t < 1.85:
                run_card_shown = True
                if run_card_t < 0.065:
                    f = run_card_t / 0.065
                    r_alpha = f
                    r_scale = 1.08 - 0.08 * (f * f * (3.0 - 2.0 * f))
                elif run_card_t < 1.50:
                    r_alpha = 1.0
                    r_scale = 1.0
                else:
                    f = min(1.0, (run_card_t - 1.50) / 0.35)
                    r_alpha = 1.0 - f * f
                    r_scale = 1.0 + 0.015 * f
                renderer.draw_title(r_alpha, r_scale, kind='run')
            else:
                run_card_t = -1.0

        if args.smoke and elapsed >= args.smoke:
            if args.capture:
                renderer.screenshot(args.capture)
            running = False

        pygame.display.flip()

        work = clock.perf_counter() - now
        budget = 1. / (60 if active else 15)
        remaining = max(0., budget - work) if (args.hidden or not active) else 0.
        if remaining > .0015:
            clock.sleep(remaining - .001)
        if elapsed > 2:
            frame_work.append(work * 1000)
            frame_sleep.append(remaining * 1000)
            frames.append(clock.perf_counter() - now)

    report = {
        'median_frame_work_ms': float(np.median(frame_work)) if frame_work else None,
        'median_frame_sleep_ms': float(np.median(frame_sleep)) if frame_sleep else None,
        'renderer': renderer.ctx.info.get('GL_RENDERER'),
        'display': renderer.size,
        'internal_resolution': renderer.target.size,
        'seconds': elapsed,
        'frames': len(frames),
        'median_fps': round(1 / float(np.median(frames)), 2) if frames else None,
        'p95_frame_ms': round(float(np.percentile(frames, 95)) * 1000, 2) if frames else None,
        'median_gpu_ms': round(float(np.median(render_times)), 2) if render_times else None,
        'visible_instances': renderer.last_visible_instances,
        'audio_initialized': soundscape.enabled or soundscape.al.enabled,
        'hrtf_enabled': soundscape.hrtf_active,
        'footsteps_played': soundscape.count,
        'position': pos.tolist(),
        'gust': g,
        'biome': BIOME_LABELS[renderer.biome_id],
        'sky_state': cycle.labels[cycle.index],
        'pixel_size': renderer.pixel_size,
        'particles': renderer.particle_count,
        'footprints': renderer.footprints.count,
        'ice_events': soundscape.ice_events,
        'forest_events': soundscape.forest_events,
        'frost_cracks_played': soundscape.frost_crack_events,
        'cabin_creaks_played': soundscape.cabin_creak_events,
        'mumbles_played': soundscape.mumble_count,
        'mumbles_rev_played': soundscape.mumble_rev_count,
        'roamer_steps_played': soundscape.roamer_step_count,
        'stalker_subs_played': soundscape.stalker_sub_count,
        'redmode_growls_played': soundscape.redmode_growl_count,
        'scissor_shears_played': soundscape.scissor_shear_count,
        'teeth_chatters_played': soundscape.teeth_chatter_count,
        'monster_breaths_played': soundscape.monster_breath_count,
        'reverse_walks_started': roamer_dir.reverse_walks_started,
        'gaze_freezes_triggered': roamer_dir.gaze_freezes_triggered,
        'peeks_started': roamer_dir.peeks_started,
        'fast_breaths_played': soundscape.fast_breath_count,
        'run_events_played': soundscape.run_events_played,
        'sarah_voice_count': soundscape.sarah_voice_count,
        'sarah_lines_triggered': sarah_lines_triggered,
        'zoom_max_seen': round(float(zoom_max_seen), 4),
        'dweller_count': len(roamer_dir.roamers) if prefs.get('monsters', False) else 0,
        'monsters_enabled': bool(prefs.get('monsters', False)),
        'redtree_track_active': soundscape.redtree_active_idx,
        'run_card_shown': run_card_shown,
        'roamer_nearest_dist': round(float(roamer_dir.nearest_dist), 2),
        'ui_collapsed': ui.collapsed,
        'input_events': input_events,
        'ui_actions': ui_actions,
        'photographs': photos,
    }
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2))
    soundscape.close()
    pygame.quit()
    return report


if __name__ == '__main__':
    try:
        main()
    except Exception:
        error = traceback.format_exc()
        try:
            (HOME / 'Snow-error.log').write_text(error)
        except OSError:
            pass
        try:
            import ctypes
            if '--hidden' in sys.argv:
                raise RuntimeError('Hidden verification failed; see log')
            ctypes.windll.user32.MessageBoxW(
                None,
                'Snow could not start. Details are in Snow-error.log.\n\n' + str(error.splitlines()[-1]),
                'Snow',
                16,
            )
        except Exception:
            pass
        raise
