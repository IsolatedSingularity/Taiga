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
from world import weather, wind_state, sun_state, dune_height, SnowParticles, Footprints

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
        self.piano_enabled=True
        self.piano_starts=0
        self.next_piano=6.
        self.piano_elapsed=0.
        self.wind=[]
        if not self.enabled:return
        pygame.mixer.set_num_channels(12)
        self.steps=[pygame.mixer.Sound(str(ROOT/'assets'/f'step{k:02}.wav')) for k in range(24)]
        self.soft_steps=[pygame.mixer.Sound(str(ROOT/'assets'/f'soft{k:02}.wav')) for k in range(18)]
        self.breath=pygame.mixer.Sound(str(ROOT/'assets'/'breath.wav'))
        for i,name in enumerate(['air','powder','hood']):
            sound=pygame.mixer.Sound(str(ROOT/'assets'/(name+'.wav')))
            channel=pygame.mixer.Channel(i)
            channel.set_volume(0)
            channel.play(sound,loops=-1,fade_ms=1800)
            self.wind.append(channel)
        self.previous_breath=-1
        pygame.mixer.music.load(str(ROOT/'assets'/'piano.ogg'))
        pygame.mixer.music.set_volume(0)

    def update(self,t,gust,yaw,speed,active,dt=0.,wind_angle=1.3):
        if not self.enabled:return
        fade=min(1,t/3.)*(0 if self.muted or not active else 1)
        if active:self.piano_elapsed+=dt
        if self.piano_enabled and active and not self.muted:
            if not pygame.mixer.music.get_busy() and self.piano_elapsed>=self.next_piano:
                pygame.mixer.music.play(fade_ms=4000)
                self.piano_starts+=1
                self.next_piano=self.piano_elapsed+104.+self.rng.uniform(25.,45.)
        pygame.mixer.music.set_volume((.22-gust*.08)*fade*(1 if self.piano_enabled else 0))
        # Head-relative wind: a sheltered ear, close hood rumble, distant air.
        pan=math.sin(wind_angle-yaw)
        levels=[.075+gust*.19,.012+gust**2*.18,.018+gust*.045]
        for i,(c,v) in enumerate(zip(self.wind,levels)):
            spread=.32 if i!=2 else .12
            c.set_volume(v*(1-pan*spread)*fade,v*(1+pan*spread)*fade)
        cycle=int(t/8.1)
        if cycle!=self.previous_breath:
            self.previous_breath=cycle
            if fade and t>4:
                c=pygame.mixer.Channel(6);c.set_volume((.08+speed*.025)*fade);c.play(self.breath)

    def step(self,speed,softness=.5):
        if not self.enabled or self.muted:return
        k=self.rng.randrange(24)
        while k==self.last:k=self.rng.randrange(24)
        self.last=k
        self.foot=1-self.foot
        self.count+=1
        c=pygame.mixer.Channel(3+self.foot)
        v=.95*(.46+min(speed,2.8)*.065)
        softness=max(.08,min(.95,softness+self.rng.uniform(-.12,.12)))
        crust=v*(1.-softness)
        c.set_volume(crust*(.90 if self.foot else 1.),crust*(1. if self.foot else .90))
        c.play(self.steps[k])
        powder=pygame.mixer.Channel(7+self.foot)
        volume=v*softness*1.15
        powder.set_volume(volume*(.90 if self.foot else 1.),volume*(1. if self.foot else .90))
        powder.play(self.rng.choice(self.soft_steps))
        self.soft_count+=int(softness>.55)

class Renderer:
    def __init__(self,size,scale=.75):
        self.ctx=moderngl.create_context(require=330)
        self.size=size
        self.scale=scale
        self.pixel_size=3
        vertices=np.array([-1,-1,3,-1,-1,3],dtype='f4')
        self.buffer=self.ctx.buffer(vertices.tobytes())
        vs=(ROOT/'scene.vert').read_text()
        scene_source=(ROOT/'scene.frag').read_text().replace('#include "terrain.glsl"',(ROOT/'terrain.glsl').read_text())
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
        cloud=pygame.image.load(str(ROOT/'assets'/'clouds.png'))
        self.clouds=self.ctx.texture(cloud.get_size(),4,pygame.image.tobytes(cloud,'RGBA'))
        self.clouds.build_mipmaps()
        self.clouds.filter=(moderngl.LINEAR_MIPMAP_LINEAR,moderngl.LINEAR)
        self.scene['clouds']=2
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
        self.particles=SnowParticles()
        self.particles.ground=self.ground
        self.particle_count=self.particles.count
        self.particle_buffer=self.ctx.buffer(self.particles.packed.tobytes(),dynamic=True)
        self.flakes=self.ctx.program(vertex_shader=(ROOT/'flakes.vert').read_text(),fragment_shader=(ROOT/'flakes.frag').read_text())
        corners=np.array([[-1,-1],[1,-1],[-1,1],[-1,1],[1,-1],[1,1]],dtype='f4')
        self.quad_buffer=self.ctx.buffer(corners.tobytes())
        self.flake_vao=self.ctx.vertex_array(self.flakes,[(self.quad_buffer,'2f','corner'),(self.particle_buffer,'3f 3f 3f 3f /i','position','velocity','shape','character')])
        self.flakes['crystals']=6;self.flakes['depthMap']=7
        self.target=None;self.color=None;self.depth=None;self.particle_target=None
        self.resize(size,scale)
        self.font=pygame.font.SysFont('Segoe UI',16)
        self.small=pygame.font.SysFont('Segoe UI',14)
        self.hud_program=self.ctx.program(vertex_shader=vs,fragment_shader='''#version 330
uniform sampler2D overlay;in vec2 uv;out vec4 frag;
void main(){frag=texture(overlay,vec2(uv.x,1.-uv.y));}''')
        self.hud_vao=self.ctx.simple_vertex_array(self.hud_program,self.buffer,'in_pos')
        self.hud_tex=None
        self.hud_key=None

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
        return dune_height(x,z)+micro

    def draw(self,pos,basis,t,gust,wind_travel,breath,dt=1/60):
        c=self.ctx
        self.particles.update(pos,t,dt)
        self.particle_buffer.write(self.particles.packed.tobytes())
        self.footprints.follow(pos[[0,2]])
        self.footprints.erode(dt,gust)
        if self.footprints.dirty:
            self.imprints.write(self.footprints.height.tobytes());self.footprints.dirty=False
        sun,daylight,starlight=sun_state(t)
        self.target.use();c.viewport=(0,0,*self.target.size)
        c.disable(moderngl.BLEND|moderngl.DEPTH_TEST)
        self.snow.use(0);self.noise.use(1);self.clouds.use(2)
        self.volume.use(3);self.atmosphere.use(4);self.imprints.use(5)
        s=self.scene
        s['resolution']=self.target.size;s['camera']=tuple(pos)
        s['basis'].write(basis.T.copy().tobytes())
        s['time']=t;s['gust']=gust;s['breath']=breath
        s['windTravel']=tuple(wind_travel)
        s['sun']=tuple(sun);s['daylight']=daylight;s['starlight']=starlight
        s['footprintCenter']=tuple(self.footprints.center)
        self.scene_vao.render(moderngl.TRIANGLES)
        # Sample the depth attachment only after detaching it from the draw target.
        self.particle_target.use();self.depth.use(7);self.crystals.use(6)
        c.enable(moderngl.BLEND|moderngl.PROGRAM_POINT_SIZE)
        c.blend_func=(moderngl.SRC_ALPHA,moderngl.ONE_MINUS_SRC_ALPHA)
        f=self.flakes
        f['camera']=tuple(pos);f['basis'].write(basis.T.copy().tobytes())
        f['resolution']=self.target.size;f['time']=t;f['sun']=tuple(sun);f['daylight']=daylight
        self.flake_vao.render(moderngl.TRIANGLES,instances=self.particle_count)
        c.disable(moderngl.BLEND)
        c.screen.use();c.viewport=(0,0,*self.size)
        self.color.use(0)
        self.screen['internalSize']=self.target.size
        self.screen['colorSteps']=31. if self.pixel_size==3 else (47. if self.pixel_size==2 else 127.)
        self.screen_vao.render(moderngl.TRIANGLES)

    def overlay(self,lines):
        if not lines:return
        key=(tuple(lines),self.size)
        if key!=self.hud_key:
            surface=pygame.Surface(self.size,pygame.SRCALPHA)
            h=self.size[1]
            for i,line in enumerate(lines):
                rendered=self.small.render(line,True,(237,241,245))
                shadow=self.small.render(line,True,(25,38,52))
                x=(self.size[0]-rendered.get_width())//2
                y=h-52+(i-len(lines)+1)*24
                surface.blit(shadow,(x+1,y+1));surface.blit(rendered,(x,y))
            if self.hud_tex:self.hud_tex.release()
            self.hud_tex=self.ctx.texture(self.size,4,pygame.image.tobytes(surface,'RGBA'))
            self.hud_key=key
        self.ctx.enable(moderngl.BLEND)
        self.hud_tex.use(0);self.hud_vao.render(moderngl.TRIANGLES)
        self.ctx.disable(moderngl.BLEND)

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
    parser.add_argument('--yaw',type=float,default=-.12)
    parser.add_argument('--pitch',type=float,default=-.10)
    parser.add_argument('--scale',type=float,default=1.)
    parser.add_argument('--report',type=str)
    parser.add_argument('--test-controls',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    pygame.mixer.pre_init(44100,-16,2,1024)
    pygame.init()
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION,3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION,3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK,pygame.GL_CONTEXT_PROFILE_CORE)
    desktop=pygame.display.get_desktop_sizes()[0]
    size=(1280,720) if args.windowed else desktop
    flags=pygame.OPENGL|pygame.DOUBLEBUF|(pygame.RESIZABLE if args.windowed else pygame.FULLSCREEN)
    pygame.display.set_mode(size,flags,vsync=1)
    pygame.display.set_caption('Snow')
    pygame.display.set_icon(pygame.image.load(str(ROOT/'assets'/'icon.png')))
    renderer=Renderer(size,max(.4,min(1.,args.scale)))
    audio=Audio()
    captured=not args.smoke
    pygame.event.set_grab(captured);pygame.mouse.set_visible(not captured);pygame.mouse.get_rel()
    pos=np.array([0.,1.68,0.],dtype='f4')
    velocity=np.zeros(2)
    yaw=args.yaw;pitch=args.pitch
    t=args.time;elapsed=0.;wind_travel=np.zeros(2,dtype='f4');distance=0.;phase=0.
    running=True;help_until=7.;help_on=False;bob_enabled=True
    timer=pygame.time.Clock();frames=deque(maxlen=7200);render_times=deque(maxlen=7200)
    start=clock.perf_counter();last=start
    active=True;quality_notice=0;quality_hold=0;windowed=args.windowed
    test_actions=[(2,pygame.K_F1),(3,pygame.K_F2),(4,pygame.K_F2),(5,pygame.K_F2),
                  (6,pygame.K_p),(7,pygame.K_p),(8,pygame.K_F11),(10,pygame.K_F11),
                  (11,pygame.K_m),(12,pygame.K_m),(13,pygame.K_TAB),(14,pygame.K_TAB),
                  (15,pygame.K_F1)] if args.test_controls else []
    input_events=[]
    query=renderer.ctx.query(time=True)
    while running:
        now=clock.perf_counter();dt=min(.05,now-last);last=now
        elapsed=now-start
        if test_actions and elapsed>=test_actions[0][0]:
            _,key=test_actions.pop(0)
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN,key=key))
        for e in pygame.event.get():
            if e.type==pygame.QUIT:running=False
            elif e.type==pygame.KEYDOWN:
                input_events.append({'time':round(elapsed,2),'key':pygame.key.name(e.key)})
                if args.report:
                    Path(args.report+'.events').write_text(json.dumps(input_events))
                if e.key==pygame.K_ESCAPE:running=False
                elif e.key==pygame.K_TAB:
                    captured=not captured
                    pygame.event.set_grab(captured);pygame.mouse.set_visible(not captured);pygame.mouse.get_rel()
                elif e.key==pygame.K_F1:help_on=not help_on
                elif e.key==pygame.K_F2:
                    renderer.pixel_size={3:2,2:1,1:3}[renderer.pixel_size]
                    renderer.resize(renderer.size);quality_notice=elapsed+3
                elif e.key==pygame.K_m:audio.muted=not audio.muted
                elif e.key==pygame.K_p:audio.piano_enabled=not audio.piano_enabled
                elif e.key==pygame.K_b:bob_enabled=not bob_enabled
                elif e.key==pygame.K_F3:
                    scales=[.5,.67,.75,1.]
                    next_scale=next((s for s in scales if s>renderer.scale+.01),.5)
                    renderer.resize(renderer.size,next_scale);quality_notice=elapsed+3;quality_hold=elapsed+30
                elif e.key==pygame.K_F11:
                    windowed=not windowed
                    newsize=(1280,720) if windowed else desktop
                    pygame.display.set_mode(newsize,pygame.OPENGL|pygame.DOUBLEBUF|(pygame.RESIZABLE if windowed else pygame.FULLSCREEN),vsync=1)
                    renderer.resize(newsize)
                elif e.key==pygame.K_F12:
                    folder=HOME/'Screenshots';folder.mkdir(exist_ok=True)
                    renderer.screenshot(folder/f'Snow-{clock.strftime("%Y%m%d-%H%M%S")}.png')
            elif e.type==pygame.MOUSEBUTTONDOWN and e.button==1 and not captured:
                captured=True;pygame.event.set_grab(True);pygame.mouse.set_visible(False);pygame.mouse.get_rel()
            elif e.type==pygame.WINDOWFOCUSLOST:
                captured=False;active=False;velocity[:]=0
                pygame.event.set_grab(False);pygame.mouse.set_visible(True)
                if audio.enabled:
                    pygame.mixer.pause();pygame.mixer.music.pause()
            elif e.type==pygame.WINDOWFOCUSGAINED:
                active=True
                if audio.enabled:
                    pygame.mixer.unpause();pygame.mixer.music.unpause()
            elif e.type==pygame.VIDEORESIZE and windowed:
                renderer.resize((max(320,e.w),max(180,e.h)))
        if not running:break
        if active or args.smoke:
            t+=dt
        keys=pygame.key.get_pressed()
        moving=active and captured
        if moving:
            mx,my=pygame.mouse.get_rel()
            yaw+=mx*.0018;pitch=max(-1.42,min(1.42,pitch-my*.0018))
            yaw+=(keys[pygame.K_RIGHT]-keys[pygame.K_LEFT])*dt*.8
            pitch=max(-1.42,min(1.42,pitch+(keys[pygame.K_UP]-keys[pygame.K_DOWN])*dt*.6))
        forward=float(keys[pygame.K_w]-keys[pygame.K_s]) if moving else 0.
        side=float(keys[pygame.K_d]-keys[pygame.K_a]) if moving else 0.
        target_speed=2.35 if moving and keys[pygame.K_LSHIFT] else 1.32
        if moving and keys[pygame.K_LCTRL]:target_speed=.60
        if args.tour:
            forward=1.;yaw=args.yaw+math.sin(elapsed*.10)*.35
        desired=np.array([math.sin(yaw)*forward+math.cos(yaw)*side,math.cos(yaw)*forward-math.sin(yaw)*side])
        norm=np.linalg.norm(desired)
        if norm>0:desired*=target_speed/norm
        velocity+=(desired-velocity)*(1-math.exp(-dt*7.5))
        delta=velocity*dt
        pos[[0,2]]+=delta
        travelled=float(np.linalg.norm(delta));speed=float(np.linalg.norm(velocity))
        distance+=travelled;phase+=travelled/.76*math.pi
        if distance>=.76:
            distance%=.76
            softness=snow_softness(float(pos[0]),float(pos[2]))
            audio.step(speed,softness)
            renderer.footprints.stamp(float(pos[0]),float(pos[2]),yaw,renderer.footprints.count%2,softness)
        bob=min(1.,speed)*(.013*math.cos(phase*2)) if bob_enabled else 0.
        pos[1]=1.68+renderer.ground(float(pos[0]),float(pos[2]))+bob
        roll=.0022*math.sin(phase)*min(1,speed) if bob_enabled else 0.
        basis=camera_basis(yaw,pitch,roll)
        g,wind=wind_state(t)
        simulation_dt=dt if active or args.smoke else 0.
        wind_travel+=simulation_dt*wind
        breath=max(0,math.sin((t%8.1)/8.1*math.tau))**3
        audio.update(t,g,yaw,speed,active,dt,math.atan2(float(wind[0]),float(wind[1])))
        with query:
            renderer.draw(pos,basis,t,g,wind_travel,breath,simulation_dt)
        if elapsed>1:
            render_times.append(query.elapsed/1e6)
        lines=[]
        if elapsed<help_until or help_on:
            lines=['W A S D   walk     ·     Mouse   look     ·     Shift   faster     ·     Ctrl   slower',
                   'Esc   leave     ·     Tab   release mouse     ·     F1   keys']
            if help_on:lines+=['M   sound     ·     P   piano     ·     B   sway     ·     F2   pixels     ·     F3   resolution     ·     F11   fullscreen     ·     F12   photo']
        elif not captured and not args.smoke:lines=['Click to return to the snow     ·     Esc to leave']
        if elapsed<quality_notice:lines+=[f'Render resolution: {renderer.target.size[0]} × {renderer.target.size[1]}']
        renderer.overlay(lines)
        if args.smoke and elapsed>=args.smoke:
            if args.capture:renderer.screenshot(args.capture)
            running=False
        pygame.display.flip()
        # Maintain a gentle power budget. Reduce resolution only on sustained GPU load.
        if len(render_times)>120 and elapsed>quality_hold+5 and renderer.scale>.50:
            if np.median(list(render_times)[-90:])>20:
                renderer.resize(renderer.size,max(.5,renderer.scale-.1));quality_hold=elapsed
        timer.tick(60 if active or args.smoke else 15)
        if elapsed>2:frames.append(clock.perf_counter()-now)
    report={'renderer':renderer.ctx.info.get('GL_RENDERER'),'display':renderer.size,
            'internal_resolution':renderer.target.size,'seconds':elapsed,'frames':len(frames),
            'median_fps':round(1/float(np.median(frames)),2) if frames else None,
            'p95_frame_ms':round(float(np.percentile(frames,95))*1000,2) if frames else None,
            'median_gpu_ms':round(float(np.median(render_times)),2) if render_times else None,
            'audio_initialized':audio.enabled,'footsteps_played':audio.count,'position':pos.tolist(),
            'gust':g,'input_events':input_events,'muted':audio.muted,'soft_steps':audio.soft_count,
            'pixel_size':renderer.pixel_size,'particles':renderer.particle_count,
            'footprints':renderer.footprints.count,'particle_contacts':renderer.particles.contact_count,
            'sun_elevation_degrees':float(np.rad2deg(np.arcsin(sun_state(t)[0][1]))),
            'piano_started':audio.piano_starts,'piano_enabled':audio.piano_enabled,
            'camera_sway':bob_enabled,'mouse_captured':captured,'help_visible':help_on,
            'windowed':windowed,'gl_framebuffer_size':renderer.ctx.screen.size}
    if args.report:Path(args.report).write_text(json.dumps(report,indent=2))
    pygame.quit()
    return report

if __name__=='__main__':
    try:
        main()
    except Exception:
        error=traceback.format_exc()
        try:(HOME/'Snow-error.log').write_text(error)
        except OSError:pass
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None,'Snow could not start. Details are in Snow-error.log.\n\n'+str(error.splitlines()[-1]),'Snow',16)
        except Exception:pass
        raise
