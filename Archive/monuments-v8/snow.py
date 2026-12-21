"""SNOW. A small native winter walking experience. OpenGL 3.3 / SDL2."""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import time as clock
import traceback
from collections import deque

os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'
os.environ['SDL_WINDOWS_DPI_AWARENESS'] = 'permonitorv2'
if sys.platform == 'win32':
    import ctypes
    ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
import numpy as np
import pygame
import moderngl
from world import weather, wind_state, sun_state, dune_height, SnowParticles, Footprints, SceneCycle, landscape_data
from sky_control import control_rect, draw_control, FieldUI
from landmarks import parameters, ANCHOR_XZ, LandmarkTransition, resolve_position, shelter_amount
from audio_mix import play_at
from soundscape import Soundscape, OUTPUT_GAIN, CHANNEL_COUNT
from interaction import WalkAssist, Listening, listening_surface
from winter_air import WinterAir
import preferences
from gpu_snow import GpuSnowParticles

ROOT = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parent))
HOME = Path(sys.executable).parent if getattr(sys, 'frozen', False) else Path(__file__).resolve().parent

def camera_basis(yaw,pitch,roll=0.):
    forward=np.array([math.sin(yaw)*math.cos(pitch),math.sin(pitch),math.cos(yaw)*math.cos(pitch)])
    right=np.array([math.cos(yaw),0.,-math.sin(yaw)])
    up=np.cross(forward,right)
    r=right*math.cos(roll)+up*math.sin(roll)
    u=up*math.cos(roll)-right*math.sin(roll)
    return np.column_stack([r,u,forward]).astype('f4')

def snow_softness(x,z):
    # Coherent patches: several softer footfalls together, not random volume changes.
    return .5+.32*math.sin(x*.23+z*.18)+.14*math.sin(z*.43-x*.31)

class Audio:
    def __init__(self):
        self.enabled=pygame.mixer.get_init() is not None
        self.muted=False
        self.rng=random.Random()
        self.last=-1
        self.foot=0
        self.count=0
        self.soft_count=0
        self.step_duck=0.;self.dense_count=0;self.last_dense=-1
        self.rain=0.;self.last_dry=None
        self.master=.75;self.wind_gain=.8;self.music_gain=.32;self.shelter=0.;self.listening=0.;self.ice_fog=0.
        self.piano_enabled=False
        self.piano_starts=0
        self.next_piano=6.
        self.piano_elapsed=0.
        self.wind=[];self.oneshots={};self.active=True
        if not self.enabled:return
        pygame.mixer.set_num_channels(CHANNEL_COUNT)
        self.steps=[pygame.mixer.Sound(str(ROOT/'assets'/f'step{k:02}.wav')) for k in range(24)]
        self.soft_steps=[pygame.mixer.Sound(str(ROOT/'assets'/f'soft{k:02}.wav')) for k in range(18)]
        self.dense_steps=[pygame.mixer.Sound(str(ROOT/'assets'/f'dense{k:02}.wav')) for k in range(16)]
        self.wet_steps=[pygame.mixer.Sound(str(ROOT/'assets'/f'wetstep{k}.wav')) for k in range(8)]
        self.pcm_cache={}
        self.breath=pygame.mixer.Sound(str(ROOT/'assets'/'breath.wav'))
        for i,name in enumerate(['air','powder','hood']):
            sound=pygame.mixer.Sound(str(ROOT/'assets'/(name+'.wav')))
            channel=pygame.mixer.Channel(i)
            play_at(channel,sound,0.,loops=-1)
            self.wind.append(channel)
        self.previous_breath=-1
        pygame.mixer.music.load(str(ROOT/'assets'/'piano.ogg'))
        pygame.mixer.music.set_volume(0)

    def update(self,t,gust,yaw,speed,active,dt=0.,wind_angle=1.3):
        if not self.enabled:return
        self.step_duck=max(0.,self.step_duck-dt/.32)
        fade=min(1,t/3.)*(0 if self.muted or not active else self.master*OUTPUT_GAIN)
        self.active=active
        # Rescale voices already playing as sliders, mute and focus change.
        # Soundscape owns its own channels and mute policy.
        for index,(left,right) in self.oneshots.items():
            pygame.mixer.Channel(index).set_volume(left*fade*self.wind_gain,right*fade*self.wind_gain)
        if active:self.piano_elapsed+=dt
        if self.piano_enabled and active and not self.muted:
            if not pygame.mixer.music.get_busy() and self.piano_elapsed>=self.next_piano:
                pygame.mixer.music.play(fade_ms=4000)
                self.piano_starts+=1
                self.next_piano=self.piano_elapsed+104.+self.rng.uniform(25.,45.)
        pygame.mixer.music.set_volume((.19-gust*.06)*(1.-self.step_duck*.12)*fade*self.music_gain*(1 if self.piano_enabled else 0)*(1.-self.listening*.85))
        # Head-relative wind: a sheltered ear, close hood rumble, distant air.
        pan=math.sin(wind_angle-yaw)
        levels=[.060+gust*.16,.010+gust**2*.15,.014+gust*.035]
        levels[0]*=1.-self.shelter*.65;levels[1]*=1.-self.shelter*.85
        levels[2]+=self.shelter*.016
        levels[0]*=(1.-self.listening*.72)*(1.-self.ice_fog*.15);levels[1]*=1.-self.listening*.72
        levels=[v*(1.-self.step_duck*.24)*self.wind_gain for v in levels]
        for i,(c,v) in enumerate(zip(self.wind,levels)):
            spread=.32 if i!=2 else .12
            c.set_volume(v*(1-pan*spread)*fade,v*(1+pan*spread)*fade)
        cycle=int(t/8.1)
        if cycle!=self.previous_breath:
            self.previous_breath=cycle
            if fade and t>4:
                self._play(6,self.breath,.08+min(speed,2.8)*.025,.08+min(speed,2.8)*.025)

    def _play(self,index,sound,left,right):
        self.oneshots[index]=(left,right)
        gain=self.master*self.wind_gain*OUTPUT_GAIN
        play_at(pygame.mixer.Channel(index),sound,left*gain,right*gain)

    def step(self,speed,softness=.5):
        if not self.enabled or self.muted or not self.active:return
        k=self.rng.randrange(24)
        while k==self.last:k=self.rng.randrange(24)
        self.last=k
        self.foot=1-self.foot
        self.count+=1
        v=.95*(.46+min(speed,2.8)*.065)
        softness=max(.08,min(.95,softness+self.rng.uniform(-.12,.12)))
        self.step_duck=1.
        # Smooth material weights, each with its own pressure/release envelope.
        weights=np.array([(1-softness)**1.7,softness**1.2,1.8*softness*(1-softness)])
        weights/=weights.sum()
        v*=1.-self.rain*.72
        crust=v*weights[0]
        reflected=[]
        reflected.append((self.steps[k],crust))
        self._play(3+self.foot,self.steps[k],crust*(.90 if self.foot else 1.),crust*(1. if self.foot else .90))
        volume=v*weights[1]*1.4
        soft_sound=self.rng.choice(self.soft_steps);reflected.append((soft_sound,volume))
        self._play(7+self.foot,soft_sound,volume*(.90 if self.foot else 1.),volume*(1. if self.foot else .90))
        self.soft_count+=int(softness>.55)
        k=self.rng.randrange(16)
        while k==self.last_dense:k=self.rng.randrange(16)
        self.last_dense=k
        level=v*weights[2]*1.15
        reflected.append((self.dense_steps[k],level))
        self._play(9+self.foot,self.dense_steps[k],level*(.9 if self.foot else 1.),level*(1. if self.foot else .9));self.dense_count+=1
        wet_sound=self.rng.choice(self.wet_steps);wet_level=self.rain*.46
        self._play(22+self.foot,wet_sound,wet_level,wet_level);reflected.append((wet_sound,wet_level))
        waves=[]
        for sound,gain in reflected:
            key=id(sound)
            if key not in self.pcm_cache:self.pcm_cache[key]=pygame.sndarray.array(sound).astype(float)/32768.
            waves.append((self.pcm_cache[key],gain))
        dry=np.zeros((max(len(a) for a,g in waves),2))
        for a,g in waves:dry[:len(a)]+=a*g
        self.last_dry=dry

class Renderer:
    def __init__(self,size,scale=.75):
        self.ctx=moderngl.create_context(require=330)
        self.size=size
        self.scale=scale
        self.pixel_size=2
        self.exposure=1.
        self.landmark_state=0;self.landmark_visibility=1.;self.landmark_profile=None;self.rain=0.;self.interaction=0.
        vertices=np.array([-1,-1,3,-1,-1,3],dtype='f4')
        self.buffer=self.ctx.buffer(vertices.tobytes())
        vs=(ROOT/'scene.vert').read_text()
        scene_source=(ROOT/'scene.frag').read_text().replace('#include "terrain.glsl"',(ROOT/'terrain.glsl').read_text())
        scene_source=scene_source.replace('#include "landmarks.glsl"',(ROOT/'landmarks.glsl').read_text(encoding='utf-8-sig'))
        self.scene=self.ctx.program(vertex_shader=vs,fragment_shader=scene_source)
        self.screen=self.ctx.program(vertex_shader=vs,fragment_shader=(ROOT/'present.frag').read_text())
        self.scene_vao=self.ctx.simple_vertex_array(self.scene,self.buffer,'in_pos')
        self.screen_vao=self.ctx.simple_vertex_array(self.screen,self.buffer,'in_pos')
        data=np.load(ROOT/'assets'/'snow.npy')
        self.height_data=data[:,:,0].astype('f4')
        self.snow=self.ctx.texture((data.shape[1],data.shape[0]),4,data.tobytes(),dtype='f2')
        self.snow.build_mipmaps()
        self.snow.filter=(moderngl.LINEAR_MIPMAP_LINEAR,moderngl.LINEAR)
        self.snow.anisotropy=min(8.,self.ctx.max_anisotropy)
        img=pygame.image.load(str(ROOT/'assets'/'noise.png'))
        self.noise=self.ctx.texture(img.get_size(),4,pygame.image.tobytes(img,'RGBA'))
        self.noise.build_mipmaps()
        self.noise.filter=(moderngl.LINEAR_MIPMAP_LINEAR,moderngl.LINEAR)
        sky=np.load(ROOT/'assets'/'sky-photo.npy')
        self.sky_photo=self.ctx.texture((sky.shape[1],sky.shape[0]),4,sky.tobytes(),dtype='f2')
        self.sky_photo.build_mipmaps();self.sky_photo.repeat_y=False
        self.sky_photo.filter=(moderngl.LINEAR_MIPMAP_LINEAR,moderngl.LINEAR)
        stars=np.load(ROOT/'assets'/'star-map.npy')
        self.stars=self.ctx.texture((stars.shape[1],stars.shape[0]),3,stars.tobytes(),dtype='f2')
        self.stars.build_mipmaps();self.stars.repeat_y=False
        self.stars.filter=(moderngl.LINEAR_MIPMAP_LINEAR,moderngl.LINEAR)
        land=landscape_data()
        self.landscape=self.ctx.texture((1024,1024),3,land.tobytes(),dtype='f4')
        self.landscape.filter=(moderngl.LINEAR,moderngl.LINEAR)
        self.scene['landscape']=8;self.scene['starMap']=9
        self.concrete=[]
        for unit,name in enumerate(('albedo','normal','roughness'),10):
            img=pygame.image.load(str(ROOT/'assets'/f'concrete-{name}.jpg'))
            tex=self.ctx.texture(img.get_size(),3,pygame.image.tobytes(img,'RGB'));tex.build_mipmaps()
            tex.filter=(moderngl.LINEAR_MIPMAP_LINEAR,moderngl.LINEAR);tex.anisotropy=min(8.,self.ctx.max_anisotropy)
            self.concrete.append(tex)
        self.scene['concreteAlbedo']=10;self.scene['concreteNormal']=11;self.scene['concreteRoughness']=12
        self.scene['skyPhoto']=2
        self.scene['snow']=0;self.scene['noiseTex']=1
        volume=np.load(ROOT/'assets'/'cloud-volume.npy')
        self.volume=self.ctx.texture3d((96,96,96),2,volume.tobytes())
        self.volume.build_mipmaps()
        self.volume.filter=(moderngl.LINEAR_MIPMAP_LINEAR,moderngl.LINEAR)
        lut=np.load(ROOT/'assets'/'atmosphere.npy')
        self.atmosphere=self.ctx.texture3d((96,48,40),3,lut.tobytes(),dtype='f2')
        self.atmosphere.filter=(moderngl.LINEAR,moderngl.LINEAR)
        self.atmosphere.repeat_x=False;self.atmosphere.repeat_y=False;self.atmosphere.repeat_z=False
        self.footprints=Footprints()
        self.imprints=self.ctx.texture((768,768),1,self.footprints.height.tobytes(),dtype='f4')
        self.imprints.filter=(moderngl.LINEAR,moderngl.LINEAR)
        self.scene['cloudVolume']=3;self.scene['atmosphere']=4;self.scene['footprints']=5
        crystal=pygame.image.load(str(ROOT/'assets'/'crystals.png'))
        self.crystals=self.ctx.texture(crystal.get_size(),4,pygame.image.tobytes(crystal,'RGBA'))
        self.crystals.build_mipmaps()
        self.crystals.filter=(moderngl.LINEAR_MIPMAP_LINEAR,moderngl.LINEAR)
        self.particles=GpuSnowParticles(self.ctx,self.ground,self.snow,self.landscape)
        self.particle_count=self.particles.count
        self.flakes=self.ctx.program(vertex_shader=(ROOT/'flakes.vert').read_text().replace('#include "landmarks.glsl"',(ROOT/'landmarks.glsl').read_text(encoding='utf-8-sig')),fragment_shader=(ROOT/'flakes.frag').read_text())
        corners=np.array([[-1,-1],[1,-1],[-1,1],[-1,1],[1,-1],[1,1]],dtype='f4')
        self.quad_buffer=self.ctx.buffer(corners.tobytes())
        self.flake_vaos=[self.ctx.vertex_array(self.flakes,[(self.quad_buffer,'2f','corner'),(buffer,'3f 3f 3f 3f 4x /i','position','velocity','shape','character')]) for buffer in self.particles.buffers]
        rain_source=(ROOT/'rain.vert').read_text().replace('#include "terrain.glsl"',(ROOT/'terrain.glsl').read_text()).replace('#include "landmarks.glsl"',(ROOT/'landmarks.glsl').read_text())
        self.rain_program=self.ctx.program(vertex_shader=rain_source,fragment_shader=(ROOT/'rain.frag').read_text())
        self.rain_vao=self.ctx.simple_vertex_array(self.rain_program,self.quad_buffer,'corner')
        self.rain_program['landscape']=8;self.rain_program['depthMap']=7
        self.flakes['crystals']=6;self.flakes['depthMap']=7;self.flakes['sceneColor']=0
        self.target=None;self.color=None;self.depth=None;self.particle_target=None
        self.resize(size,scale)
        self.font=pygame.font.Font(str(ROOT/'assets'/'InstrumentSans.ttf'),18)
        self.small=pygame.font.Font(str(ROOT/'assets'/'InstrumentSans.ttf'),14)
        self.hud_program=self.ctx.program(vertex_shader=vs,fragment_shader='''#version 330
uniform sampler2D overlay;in vec2 uv;out vec4 frag;
void main(){frag=texture(overlay,vec2(uv.x,1.-uv.y));}''')
        self.hud_vao=self.ctx.simple_vertex_array(self.hud_program,self.buffer,'in_pos')
        self.hud_tex=None
        self.hud_key=None
        self.control_texture=None;self.control_key=None
        self.ui_texture=None;self.ui_key=None
        self.landmark_base=float(self.ground(*ANCHOR_XZ))

    def resize(self,size,scale=None):
        self.size=size
        if scale is not None:self.scale=scale
        w,h=size
        internal=(max(240,int(w*self.scale/self.pixel_size)),max(150,int(h*self.scale/self.pixel_size)))
        if self.target:
            self.target.release();self.particle_target.release();self.color.release();self.depth.release()
        self.color=self.ctx.texture(internal,3)
        self.color.filter=(moderngl.NEAREST,moderngl.NEAREST)
        self.depth=self.ctx.texture(internal,1,dtype='f4')
        self.depth.filter=(moderngl.NEAREST,moderngl.NEAREST)
        self.target=self.ctx.framebuffer(color_attachments=[self.color,self.depth])
        self.particle_target=self.ctx.framebuffer(color_attachments=[self.color])

    def ground(self,x,z):
        # Match OpenGL's repeating, texel-centred bilinear material sampling.
        n=self.height_data.shape[0]
        fx=np.asarray(x)*n/32.-.5;fz=np.asarray(z)*n/32.-.5
        ix=np.floor(fx).astype(int);iz=np.floor(fz).astype(int)
        ax=fx-ix;az=fz-iz;h=self.height_data
        micro=(h[iz%n,ix%n]*(1-ax)+h[iz%n,(ix+1)%n]*ax)*(1-az)
        micro+=(h[(iz+1)%n,ix%n]*(1-ax)+h[(iz+1)%n,(ix+1)%n]*ax)*az
        return dune_height(x,z)+micro*.28

    def draw(self,pos,basis,t,gust,wind_travel,breath,dt=1/60,sky_time=None,storm=0.,air=None):
        c=self.ctx
        air=air or WinterAir.sample(t,gust,storm,t if sky_time is None else sky_time)
        self.particles.storm=storm
        self.particles.update(pos,t,dt)
        self.footprints.follow(pos[[0,2]])
        self.footprints.erode(dt,gust)
        if self.footprints.dirty:
            self.imprints.write(self.footprints.height.tobytes());self.footprints.dirty=False
        sun,daylight,starlight=sun_state(t if sky_time is None else sky_time)
        self.target.use();c.viewport=(0,0,*self.target.size)
        c.disable(moderngl.BLEND|moderngl.DEPTH_TEST)
        self.snow.use(0);self.noise.use(1);self.sky_photo.use(2);self.landscape.use(8);self.stars.use(9)
        self.volume.use(3);self.atmosphere.use(4);self.imprints.use(5)
        s=self.scene
        s['resolution']=self.target.size;s['camera']=tuple(pos)
        s['basis'].write(basis.T.copy().tobytes())
        s['rain']=self.rain;s['interaction']=self.interaction
        for unit,tex in enumerate(self.concrete,10):tex.use(unit)
        s['time']=t;s['gust']=gust;s['breath']=breath;s['storm']=storm
        s['winterAir']=(air.crystals,air.fog,air.drift)
        s['windTravel']=tuple(wind_travel)
        s['sun']=tuple(sun);s['daylight']=daylight;s['starlight']=starlight
        s['footprintCenter']=tuple(self.footprints.center)
        s['landmarkVisibility']=self.landmark_visibility
        profile=parameters(self.landmark_state) if self.landmark_profile is None else self.landmark_profile
        s['structureA']=tuple(profile[:4]);s['structureB']=tuple(profile[4:])
        s['landmarkOrigin']=(ANCHOR_XZ[0],self.landmark_base,ANCHOR_XZ[1]);s['exposure']=self.exposure
        self.scene_vao.render(moderngl.TRIANGLES)
        c.disable(moderngl.BLEND)
        c.screen.use();c.viewport=(0,0,*self.size)
        self.color.use(0)
        self.screen['internalSize']=self.target.size
        self.screen['colorSteps']=31. if self.pixel_size==3 else (47. if self.pixel_size==2 else 127.)
        self.screen_vao.render(moderngl.TRIANGLES)

        # Depth-tested native-resolution crystals retain angular silhouettes.
        c.screen.use();self.depth.use(7);self.crystals.use(6)
        c.enable(moderngl.BLEND|moderngl.PROGRAM_POINT_SIZE)
        c.blend_func=(moderngl.SRC_ALPHA,moderngl.ONE_MINUS_SRC_ALPHA)
        f=self.flakes
        f['camera']=tuple(pos);f['basis'].write(basis.T.copy().tobytes())
        f['rain']=self.rain
        f['resolution']=self.size;f['time']=t;f['sun']=tuple(sun);f['daylight']=daylight;f['crystalAir']=air.crystals
        f['landmarkVisibility']=self.landmark_visibility
        f['structureA']=tuple(profile[:4]);f['structureB']=tuple(profile[4:])
        f['landmarkOrigin']=(ANCHOR_XZ[0],self.landmark_base,ANCHOR_XZ[1])
        self.flake_vaos[self.particles.index].render(moderngl.TRIANGLES,instances=self.particle_count)
        if self.rain>.001:
            q=self.rain_program;q['camera']=tuple(pos);q['basis'].write(basis.T.copy().tobytes())
            q['resolution']=self.size;q['time']=t;q['rain']=self.rain
            q['structureA']=tuple(profile[:4]);q['structureB']=tuple(profile[4:])
            q['landmarkOrigin']=(ANCHOR_XZ[0],self.landmark_base,ANCHOR_XZ[1])
            self.rain_vao.render(moderngl.TRIANGLES,instances=2600)
        c.disable(moderngl.BLEND)

    def overlay(self,lines,context=False):
        if not lines:return
        key=(tuple(lines),self.size,context)
        if key!=self.hud_key:
            surface=pygame.Surface(self.size,pygame.SRCALPHA)
            h=self.size[1]
            for i,line in enumerate(lines):
                rendered=self.small.render(line,True,(237,241,245))
                shadow=self.small.render(line,True,(25,38,52))
                x=self.size[0]-rendered.get_width()-24 if context else (self.size[0]-rendered.get_width())//2
                y=h-52+(i-len(lines)+1)*24
                if context:pygame.draw.rect(surface,(16,18,18),(x-10,y-7,rendered.get_width()+20,rendered.get_height()+14))
                surface.blit(shadow,(x+1,y+1));surface.blit(rendered,(x,y))
            if self.hud_tex:self.hud_tex.release()
            self.hud_tex=self.ctx.texture(self.size,4,pygame.image.tobytes(surface,'RGBA'))
            self.hud_key=key
        self.ctx.enable(moderngl.BLEND)
        self.hud_tex.use(0);self.hud_vao.render(moderngl.TRIANGLES)
        self.ctx.disable(moderngl.BLEND)

    def state_control(self,cycle,captured):
        rect=control_rect(self.size)
        hover=not captured and rect.collidepoint(pygame.mouse.get_pos())
        key=(cycle.index,round(cycle.progress*30),hover)
        if key!=self.control_key:
            surface=pygame.Surface(rect.size,pygame.SRCALPHA)
            draw_control(surface,self.font,self.small,cycle,hover)
            if self.control_texture:self.control_texture.release()
            self.control_texture=self.ctx.texture(rect.size,4,pygame.image.tobytes(surface,'RGBA'))
            self.control_key=key
        self.ctx.viewport=(rect.x,self.size[1]-rect.bottom,rect.width,rect.height)
        self.ctx.enable(moderngl.BLEND)
        self.control_texture.use(0);self.hud_vao.render(moderngl.TRIANGLES)
        self.ctx.disable(moderngl.BLEND)
        self.ctx.viewport=(0,0,*self.size)

    def interface(self,ui,cycle,prefs,audio,notice=''):
        key=(ui.open,ui.page,ui.focus,ui.scroll,ui.keyboard,ui.revision,cycle.index,round(cycle.progress*20),cycle.manual,tuple(prefs.values()),audio.muted,self.size,pygame.mouse.get_pos() if ui.open else None,notice)
        if key!=self.ui_key:
            surface,self.ui_rect=ui.draw(self.size,cycle,prefs,audio,notice)
            if self.ui_texture:self.ui_texture.release()
            self.ui_texture=self.ctx.texture(surface.get_size(),3,pygame.image.tobytes(surface,'RGB'))
            self.ui_key=key
        rect=self.ui_rect
        self.ctx.viewport=(rect.x,self.size[1]-rect.bottom,rect.width,rect.height)
        self.ui_texture.use(0);self.hud_vao.render(moderngl.TRIANGLES)
        self.ctx.viewport=(0,0,*self.size)

    def screenshot(self,path):
        from PIL import Image
        data=self.ctx.screen.read(components=3,viewport=(0,0,*self.size),alignment=1)
        Image.frombytes('RGB',self.size,data).transpose(Image.Transpose.FLIP_TOP_BOTTOM).save(path)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--windowed',action='store_true')
    parser.add_argument('--smoke',type=float,default=0)
    parser.add_argument('--capture',type=str)
    parser.add_argument('--tour',action='store_true')
    parser.add_argument('--time',type=float,default=0)
    parser.add_argument('--state',type=int,choices=range(4),default=None)
    parser.add_argument('--yaw',type=float,default=0.)
    parser.add_argument('--pitch',type=float,default=.42)
    parser.add_argument('--scale',type=float,default=None)
    parser.add_argument('--report',type=str)
    parser.add_argument('--test-controls',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--hidden',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--silent',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--size',default=None,help=argparse.SUPPRESS)
    parser.add_argument('--ui-page',type=int,choices=range(4),default=None,help=argparse.SUPPRESS)
    parser.add_argument('--event-script',default=None,help=argparse.SUPPRESS)
    parser.add_argument('--settings',default=None,help=argparse.SUPPRESS)
    parser.add_argument('--photo-dir',default=None,help=argparse.SUPPRESS)
    parser.add_argument('--start-xz',type=float,nargs=2,default=None,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.silent:os.environ['SDL_AUDIODRIVER']='dummy'
    pygame.mixer.pre_init(44100,-16,2,1024)
    pygame.init()
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION,3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION,3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK,pygame.GL_CONTEXT_PROFILE_CORE)
    desktop=pygame.display.get_desktop_sizes()[0]
    windowed=args.windowed or args.hidden
    size=(1280,800) if windowed else desktop
    if args.size:size=tuple(max(m,int(v)) for v,m in zip(args.size.lower().split('x'),(640,480)))
    hidden_flag=pygame.HIDDEN if args.hidden else 0
    flags=pygame.OPENGL|pygame.DOUBLEBUF|hidden_flag|(pygame.RESIZABLE if windowed else pygame.FULLSCREEN)
    pygame.display.set_mode(size,flags,vsync=0 if args.hidden else 1)
    pygame.display.set_caption('Snow')
    pygame.display.set_icon(pygame.image.load(str(ROOT/'assets'/'icon.png')))
    settings_path=Path(args.settings) if args.settings else HOME/'Settings.json'
    prefs=preferences.load(settings_path)
    renderer=Renderer(size,prefs['scale'] if args.scale is None else max(.5,min(1.,args.scale)))
    renderer.pixel_size=prefs['pixels'];renderer.resize(size)
    audio=Audio();audio.piano_enabled=prefs['piano']
    soundscape=Soundscape(ROOT)
    cycle=SceneCycle(args.time,args.state);landmark=LandmarkTransition(cycle.index)
    ui=FieldUI(ROOT)
    if args.ui_page is not None:ui.toggle(args.ui_page)
    captured=not args.smoke and not ui.open and not args.hidden
    pygame.event.set_grab(captured);pygame.mouse.set_visible(not captured);pygame.mouse.get_rel()
    start_x,start_z=args.start_xz or (-58.,-530.)
    pos=np.array([start_x,1.68,start_z],dtype='f4');pos[1]+=renderer.ground(float(pos[0]),float(pos[2]))
    velocity=np.zeros(2);yaw=args.yaw;pitch=args.pitch
    t=args.time;elapsed=0.;wind_travel=np.zeros(2,dtype='f4');distance=0.;phase=0.
    assist=WalkAssist();listener=Listening();listen_key=False;pending_photo=False;photos=[];listen_seconds=0.
    g,wind=wind_state(t,cycle.storm);air=WinterAir.sample(t,g,cycle.storm,cycle.time)
    running=True;notice='';notice_until=0.;quality_hold=0.
    frame_work=deque(maxlen=7200);frame_sleep=deque(maxlen=7200);frames=deque(maxlen=7200);render_times=deque(maxlen=7200)
    start=clock.perf_counter();last=start;active=True;input_events=[];ui_actions=[]
    scripted=json.loads(Path(args.event_script).read_text()) if args.event_script else []
    if args.test_controls:
        scripted += [{'at':at,'key':key} for at,key in ((1,'f1'),(2,'escape'),(3,'f2'),(4,'f2'),(5,'f2'),(6,'p'),(7,'p'),(8,'f11'),(10,'f11'),(11,'m'),(12,'m'),(13,'tab'),(14,'escape'),(16,'t'),(22,'t'),(28,'t'),(34,'t'))]
    scripted.sort(key=lambda e:e['at'])
    queries=[renderer.ctx.query(time=True) for _ in range(4)];frame_number=0
    def pointer_capture(value):
        nonlocal captured,listen_key
        if not value:assist.cancel();listen_key=False;listener.cancel()
        captured=bool(value and not args.hidden)
        pygame.event.set_grab(captured);pygame.mouse.set_visible(not captured);pygame.mouse.get_rel()
        velocity[:]=0
    def persist():
        nonlocal notice,notice_until
        if not args.smoke or args.settings:
            if not preferences.save(settings_path,prefs):notice='Settings could not be saved.';notice_until=elapsed+5
    def fullscreen():
        nonlocal windowed
        windowed=not windowed
        newsize=(1280,800) if windowed else desktop
        pygame.display.set_mode(newsize,pygame.OPENGL|pygame.DOUBLEBUF|hidden_flag|(pygame.RESIZABLE if windowed else pygame.FULLSCREEN),vsync=0 if args.hidden else 1)
        renderer.resize(newsize);ui.revision+=1
    def action(result):
        nonlocal running,notice,notice_until,quality_hold
        if not result:return
        kind,value=result;ui_actions.append({'time':round(elapsed,2),'action':kind,'value':value})
        if kind=='state':cycle.select(value);landmark.select(cycle.index)
        elif kind=='resume':ui.open=False;ui.drag=None;pointer_capture(True)
        elif kind=='quit':running=False
        elif kind=='fullscreen':fullscreen()
        elif kind=='setting':
            key,value=value;prefs[key]=value
            if key=='pixels':renderer.pixel_size=value;renderer.resize(renderer.size)
            elif key=='scale':renderer.resize(renderer.size,value);quality_hold=elapsed+30
            elif key=='piano':audio.piano_enabled=value
            persist()
        ui.revision+=1
    while running:
        now=clock.perf_counter();dt=min(.05,now-last);last=now;elapsed=now-start
        while scripted and elapsed>=scripted[0]['at']:
            e=scripted.pop(0)
            if 'key' in e:pygame.event.post(pygame.event.Event(pygame.KEYUP if e.get('up',False) else pygame.KEYDOWN,key=pygame.key.key_code(e['key']),mod=e.get('mod',0)))
            elif 'click' in e:
                pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN,button=1,pos=tuple(e['click'])))
                pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP,button=1,pos=tuple(e['click'])))
            elif 'focus' in e:pygame.event.post(pygame.event.Event(pygame.WINDOWFOCUSGAINED if e['focus'] else pygame.WINDOWFOCUSLOST))
            elif 'wheel' in e:pygame.event.post(pygame.event.Event(pygame.MOUSEWHEEL,y=e['wheel'],x=0))
        for e in pygame.event.get():
            if e.type==pygame.QUIT:running=False
            elif e.type==pygame.KEYUP:
                if e.key==pygame.K_e:listen_key=False
            elif e.type==pygame.KEYDOWN:
                if e.key in (pygame.K_w,pygame.K_a,pygame.K_s,pygame.K_d):assist.cancel()
                input_events.append({'time':round(elapsed,2),'key':pygame.key.name(e.key)})
                if e.key==pygame.K_ESCAPE:
                    ui.toggle();pointer_capture(not ui.open)
                elif e.key==pygame.K_TAB and not ui.open:
                    ui.toggle();pointer_capture(False)
                elif e.key==pygame.K_F1:
                    ui.toggle(3);pointer_capture(False)
                elif e.key in (pygame.K_1,pygame.K_2,pygame.K_3,pygame.K_4):action(('state',e.key-pygame.K_1))
                elif e.key==pygame.K_t:cycle.cycle();landmark.select(cycle.index)
                elif e.key==pygame.K_m:
                    audio.muted=not audio.muted;notice='Sound muted' if audio.muted else 'Sound on';notice_until=elapsed+2
                elif e.key==pygame.K_p:action(('setting',('piano',not prefs['piano'])))
                elif e.key==pygame.K_b:action(('setting',('sway',not prefs['sway'])))
                elif e.key==pygame.K_F2:action(('setting',('pixels',{3:2,2:1,1:3}[renderer.pixel_size])))
                elif e.key==pygame.K_F3:
                    action(('setting',('scale',next((s for s in (.5,.67,.75,1.) if s>renderer.scale+.01),.5))))
                elif e.key==pygame.K_F11:fullscreen()
                elif e.key==pygame.K_q and not ui.open and active and not getattr(e,'repeat',False):
                    pointer_capture(True);assist.toggle()
                elif e.key==pygame.K_e and not ui.open and active:
                    listen_key=True;assist.cancel()
                elif e.key==pygame.K_F12:pending_photo=True
                elif ui.open:action(ui.handle(e,renderer.size,cycle,prefs,audio))
            elif e.type in (pygame.MOUSEBUTTONDOWN,pygame.MOUSEBUTTONUP,pygame.MOUSEMOTION,pygame.MOUSEWHEEL):
                if ui.open:action(ui.handle(e,renderer.size,cycle,prefs,audio))
                elif e.type==pygame.MOUSEBUTTONDOWN and e.button==1 and not captured:
                    if control_rect(renderer.size).collidepoint(e.pos):
                        ui.open=True;action(ui.handle(e,renderer.size,cycle,prefs,audio));pointer_capture(False)
                    else:pointer_capture(True)
            elif e.type==pygame.WINDOWFOCUSLOST:
                if args.hidden and not args.event_script:continue
                active=False;pointer_capture(False)
                if audio.enabled:pygame.mixer.pause();pygame.mixer.music.pause()
            elif e.type==pygame.WINDOWFOCUSGAINED:
                active=True
                if audio.enabled:pygame.mixer.unpause();pygame.mixer.music.unpause()
            elif e.type==pygame.VIDEORESIZE and windowed:
                newsize=(max(640,e.w),max(480,e.h))
                if newsize!=(e.w,e.h):pygame.display.set_mode(newsize,pygame.OPENGL|pygame.DOUBLEBUF|pygame.RESIZABLE|hidden_flag,vsync=0 if args.hidden else 1)
                renderer.resize(newsize);ui.revision+=1
        if not running:break
        sim_dt=dt if active else 0.
        t+=sim_dt;cycle.update(sim_dt);landmark.select(cycle.index)
        pos[:]=landmark.update(sim_dt,pos,renderer.landmark_base)
        keys=pygame.key.get_pressed();moving=active and (captured or bool(args.hidden and args.event_script)) and not ui.open
        if moving:
            mx,my=pygame.mouse.get_rel();factor=.0018*prefs['sensitivity']
            yaw+=mx*factor;pitch=max(-1.42,min(1.42,pitch-my*factor))
            yaw+=(keys[pygame.K_RIGHT]-keys[pygame.K_LEFT])*dt*.8
            pitch=max(-1.42,min(1.42,pitch+(keys[pygame.K_UP]-keys[pygame.K_DOWN])*dt*.6))
        target=listening_surface(pos,camera_basis(yaw,pitch)[:,2],landmark.profile,renderer.landmark_base,landmark.visibility,renderer.ground)
        engaged=listen_key and target is not None and moving
        forward=float(keys[pygame.K_w]-keys[pygame.K_s]) if moving else 0.
        side=float(keys[pygame.K_d]-keys[pygame.K_a]) if moving else 0.
        if assist.active and moving and not (forward or side):forward=1.
        if engaged:forward=side=0.;velocity[:]=0
        target_speed=5.8 if moving and keys[pygame.K_LSHIFT] else 1.65
        if moving and keys[pygame.K_LCTRL]:target_speed=.60
        if args.tour and active and not ui.open:forward=1.;yaw=args.yaw+math.sin(elapsed*.10)*.35
        desired=np.array([math.sin(yaw)*forward+math.cos(yaw)*side,math.cos(yaw)*forward-math.sin(yaw)*side])
        norm=np.linalg.norm(desired)
        if norm>0:desired*=target_speed/norm
        velocity+=(desired-velocity)*(1-math.exp(-dt*7.5))
        if ui.open or not active:velocity[:]=0
        before=pos.copy();pos[[0,2]]+=velocity*sim_dt
        pos[1]=1.68+renderer.ground(float(pos[0]),float(pos[2]))
        wall_contact=False
        if landmark.visibility>.08 and math.hypot(pos[0]-ANCHOR_XZ[0],pos[2]-ANCHOR_XZ[1])<900:
            attempted=pos.copy();pos[:]=resolve_position(pos,landmark.profile,renderer.landmark_base)
            wall_contact=float(np.linalg.norm((pos-attempted)[[0,2]]))>.001
        travelled=float(np.linalg.norm((pos-before)[[0,2]]));speed=travelled/max(dt,.0001)
        assist.check(sim_dt,speed,manual=bool(keys[pygame.K_w] or keys[pygame.K_a] or keys[pygame.K_s] or keys[pygame.K_d]),allowed=moving and not engaged,blocked=wall_contact)
        answer=listener.update(sim_dt,landmark.index,target is not None,engaged,active and not ui.open and not audio.muted and landmark.visibility>.95)
        listen_seconds+=sim_dt if engaged else 0.
        distance+=travelled;phase+=travelled/.76*math.pi
        audio.master=prefs['master'];audio.wind_gain=prefs['wind'];audio.music_gain=prefs['music'];audio.piano_enabled=prefs['piano'];audio.active=active
        g,wind=wind_state(t,cycle.storm);air=WinterAir.sample(t,g,cycle.storm,cycle.time)
        audio.rain=cycle.rain;audio.listening=listener.focus;audio.ice_fog=air.fog
        local=pos-np.array([ANCHOR_XZ[0],renderer.landmark_base,ANCHOR_XZ[1]])
        audio.shelter=shelter_amount(local,landmark.profile)*landmark.visibility
        audio.rain=cycle.rain*(1.-audio.shelter*.82)
        soundscape.mix_weights=landmark.weights;soundscape.profile=landmark.profile;soundscape.base=renderer.landmark_base;soundscape.rain=cycle.rain
        soundscape.update(sim_dt,pos,yaw,landmark.index,landmark.visibility,g,prefs['master']*prefs['structures']*(0 if audio.muted else 1),active,audio.shelter,listener.focus)
        if answer:soundscape.respond(landmark.index)
        if distance>=.76 and active and not ui.open:
            distance%=.76;softness=snow_softness(float(pos[0]),float(pos[2]))
            audio.step(speed,softness);soundscape.queue_step(audio.last_dry)
            renderer.footprints.stamp(float(pos[0]),float(pos[2]),yaw,renderer.footprints.count%2,softness)
        bob=min(1.,speed)*(.013*math.cos(phase*2)) if prefs['sway'] else 0.
        pos[1]=1.68+renderer.ground(float(pos[0]),float(pos[2]))+bob
        roll=.0022*math.sin(phase)*min(1,speed) if prefs['sway'] else 0.
        basis=camera_basis(yaw,pitch,roll);wind_travel+=sim_dt*wind
        breath=max(0,math.sin((t%8.1)/8.1*math.tau))**3
        audio.update(t,g,yaw,speed,active,sim_dt,math.atan2(float(wind[0]),float(wind[1])))
        renderer.landmark_profile=landmark.profile;renderer.rain=cycle.rain;renderer.interaction=listener.focus
        renderer.landmark_state=landmark.index;renderer.landmark_visibility=landmark.visibility;renderer.exposure=prefs['exposure']
        with queries[frame_number%4]:renderer.draw(pos,basis,t,g,wind_travel,breath,sim_dt,cycle.time,cycle.storm,air)
        if elapsed>1 and frame_number>=2:render_times.append(queries[(frame_number-2)%4].elapsed/1e6)
        frame_number+=1
        if pending_photo:
            pending_photo=False
            try:
                folder=Path(args.photo_dir) if args.photo_dir else HOME/'Screenshots';folder.mkdir(parents=True,exist_ok=True)
                path=folder/f'Snow-{clock.strftime("%Y%m%d-%H%M%S")}-{clock.time_ns()%1000000000:09d}.png'
                renderer.screenshot(path);photos.append(str(path));notice='Photograph saved in Screenshots.'
            except OSError:notice='Could not save photograph.'
            notice_until=elapsed+4
        renderer.interface(ui,cycle,prefs,audio,notice if elapsed<notice_until else '')
        if args.smoke and elapsed>=args.smoke:
            if args.capture:renderer.screenshot(args.capture)
            running=False
        pygame.display.flip()
        if len(render_times)>120 and elapsed>quality_hold+5 and renderer.scale>.5:
            if np.median(list(render_times)[-90:])>14:
                renderer.resize(renderer.size,max(.5,renderer.scale-.1));quality_hold=elapsed
        # Use the same monotonic clock for frame work and its remaining budget.
        work=clock.perf_counter()-now;budget=1./(60 if active else 15)
        remaining=max(0.,budget-work)
        if remaining:clock.sleep(remaining)
        if elapsed>2:frame_work.append(work*1000);frame_sleep.append(remaining*1000)
        if elapsed>2:frames.append(clock.perf_counter()-now)
    report={'median_frame_work_ms':float(np.median(frame_work)) if frame_work else None,'median_frame_sleep_ms':float(np.median(frame_sleep)) if frame_sleep else None,'renderer':renderer.ctx.info.get('GL_RENDERER'),'display':renderer.size,'internal_resolution':renderer.target.size,
        'seconds':elapsed,'frames':len(frames),'median_fps':round(1/float(np.median(frames)),2) if frames else None,
        'p95_frame_ms':round(float(np.percentile(frames,95))*1000,2) if frames else None,
        'median_gpu_ms':round(float(np.median(render_times)),2) if render_times else None,
        'audio_initialized':audio.enabled,'audio_driver':pygame.mixer.get_init(),'footsteps_played':audio.count,'position':pos.tolist(),
        'gust':g,'input_events':input_events,'ui_actions':ui_actions,'muted':audio.muted,'soft_steps':audio.soft_count,'dense_steps':audio.dense_count,
        'pixel_size':renderer.pixel_size,'particles':renderer.particle_count,'particle_backend':'OpenGL transform feedback',
        'footprints':renderer.footprints.count,'particle_contacts':renderer.particles.contact_count,
        'sky_state':cycle.labels[cycle.index],'sky_time':cycle.time,'storm':cycle.storm,'landmark_index':landmark.index,
        'structure_profile':landmark.profile.tolist(),'rain':cycle.rain,'landmark_swaps':landmark.swaps,'landmark_visibility':landmark.visibility,'structure_events':soundscape.events,'spatial_echoes':soundscape.echoes,'skipped_echoes':soundscape.skipped_echoes,'structure_responses':soundscape.responses,'listening_seconds':listen_seconds,'autowalk':assist.active,'photographs':photos,'winter_air':{'crystals':air.crystals,'ice_fog':air.fog,'ground_drift':air.drift},
        'piano_started':audio.piano_starts,'piano_enabled':audio.piano_enabled,'camera_sway':prefs['sway'],'mouse_captured':captured,
        'menu_open':ui.open,'menu_page':ui.page,'windowed':windowed,'settings':prefs,'active':active,'window_size':pygame.display.get_window_size(),'gl_viewport':renderer.ctx.viewport,'context_initial_framebuffer_size':renderer.ctx.screen.size}
    if args.report:Path(args.report).write_text(json.dumps(report,indent=2))
    soundscape.close();pygame.quit();return report

if __name__=='__main__':
    try:
        main()
    except Exception:
        error=traceback.format_exc()
        try:(HOME/'Snow-error.log').write_text(error)
        except OSError:pass
        try:
            import ctypes
            if '--hidden' in sys.argv:raise RuntimeError('Hidden verification failed; see log')
            ctypes.windll.user32.MessageBoxW(None,'Snow could not start. Details are in Snow-error.log.\n\n'+str(error.splitlines()[-1]),'Snow',16)
        except Exception:pass
        raise
