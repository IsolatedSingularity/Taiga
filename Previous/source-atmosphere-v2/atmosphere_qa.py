"""Render production shaders at fixed times and verify weather remains visible."""
from pathlib import Path
import json
import subprocess
import numpy as np
import pygame
from snow import Renderer,camera_basis,weather

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'atmosphere-qa'
OUT.mkdir(exist_ok=True)
pygame.init()
pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION,3)
pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION,3)
pygame.display.set_mode((1280,800),pygame.OPENGL|pygame.DOUBLEBUF)
r=Renderer((1280,800),1.)
pos=np.array([0,1.68,0],dtype='f4')
basis=camera_basis(-.12,-.1)

def frame(t,particles=5800):
    r.particle_count=particles
    r.draw(pos,basis,t,weather(t),t*1.3,0.)
    r.ctx.finish()
    return np.frombuffer(r.ctx.screen.read(viewport=(0,0,1280,800),components=3,alignment=1),dtype=np.uint8).reshape(800,1280,3)

metrics={}
for label,t in [('calm',0.),('gust',42.)]:
    no_flakes=frame(t,0).astype(float)
    flakes=frame(t).astype(float)
    difference=np.max(np.abs(flakes-no_flakes),axis=2)
    fraction=float(np.mean(difference>8))
    metrics[label+'_visible_particle_fraction']=fraction
    assert fraction>.004,('Particles do not register clearly',label,fraction)
    r.screenshot(OUT/(label+'.png'))
first=frame(42.).astype(float)
second=frame(42.25).astype(float)
metrics['moving_pixel_fraction_250ms']=float(np.mean(np.max(np.abs(first-second),axis=2)>12))
assert metrics['moving_pixel_fraction_250ms']>.01

# A short deterministic production-renderer preview, not an invented mockup.
encoder=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','1280x800','-framerate','30','-i','pipe:0','-an','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p',str(OUT/'Snow-weather.mp4')],stdin=subprocess.PIPE)
travel=0.
for i in range(180):
    pygame.event.pump()
    t=29.+i/30
    travel+=(.5+weather(t)*1.8)/30
    r.draw(pos,basis,t,weather(t),travel,0.)
    data=r.ctx.screen.read(viewport=(0,0,1280,800),components=3,alignment=1)
    a=np.frombuffer(data,dtype=np.uint8).reshape(800,1280,3)[::-1]
    encoder.stdin.write(a.tobytes())
encoder.stdin.close()
assert encoder.wait()==0
(OUT/'visibility.json').write_text(json.dumps(metrics,indent=2))
print(json.dumps(metrics))
pygame.quit()
