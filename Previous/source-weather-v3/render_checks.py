"""Check production pixels, GPU/CPU terrain agreement, and save an honest preview."""
from pathlib import Path
import json
import subprocess
import math
import numpy as np
import pygame
import moderngl
from weather_qa import context,OUT
from snow import camera_basis,ROOT
from world import weather,wind_state,dune_height

r=context()
metrics={}
def pixels():
    r.ctx.finish()
    return np.frombuffer(r.ctx.screen.read(viewport=(0,0,*r.size),components=3,alignment=1),dtype='u1').reshape(r.size[1],r.size[0],3)
pos=np.array([0.,r.ground(0.,0.)+1.68,0.],dtype='f4')
basis=camera_basis(-.12,-.10)
for name,t in [('calm',25.),('gust',51.)]:
    r.particles.reset(pos)
    travel=np.zeros(2,dtype='f4')
    for i in range(180):
        ti=t-3+i/60;g,w=wind_state(ti);travel+=w/60
        r.particles.update(pos,ti,1/60)
    r.particle_count=0;r.draw(pos,basis,t,weather(t),travel,0.,0.)
    clear=pixels().astype(float)
    r.particle_count=r.particles.count;r.draw(pos,basis,t,weather(t),travel,0.,0.)
    flakes=pixels().astype(float)
    difference=np.max(np.abs(flakes-clear),axis=2)
    metrics[name+'_particle_pixels_over_8']=float(np.mean(difference>8))
    r.screenshot(OUT/(name+'-visibility.png'))
    assert metrics[name+'_particle_pixels_over_8']>(.0005 if name=='calm' else .001),metrics

# Camera collision and rendered geometry use matching equations, verified on GPU.
points=np.random.default_rng(18).uniform(-150,150,(256,2)).astype('f4')
shader='#version 330\nin vec2 point;out float height;\n'+(ROOT/'terrain.glsl').read_text()+'\nvoid main(){height=duneHeight(point);gl_Position=vec4(0.);}'
program=r.ctx.program(vertex_shader=shader,varyings=['height'])
buf=r.ctx.buffer(points.tobytes());out=r.ctx.buffer(reserve=4*len(points))
vao=r.ctx.simple_vertex_array(program,buf,'point')
vao.transform(out,mode=moderngl.POINTS,vertices=len(points))
gpu=np.frombuffer(out.read(),dtype='f4')
cpu=dune_height(points[:,0],points[:,1])
metrics['terrain_cpu_gpu_max_error_m']=float(np.max(np.abs(gpu-cpu)))
assert metrics['terrain_cpu_gpu_max_error_m']<.0001

# Footprint difference is local and visible when looking back; eroding it changes pixels.
r.particle_count=0
lookback=camera_basis(math.pi,-.65)
r.footprints.height[:]=0;r.footprints.dirty=True
r.draw(pos,lookback,90.,weather(90),travel,0.,0.)
clean=pixels().astype(float)
for i in range(12):r.footprints.stamp(0.,-i*.65,0.,i%2,.8)
r.draw(pos,lookback,90.,weather(90),travel,0.,0.)
prints=pixels().astype(float)
metrics['footprint_changed_fraction']=float(np.mean(np.max(np.abs(prints-clean),axis=2)>8))
assert metrics['footprint_changed_fraction']>.0001
r.screenshot(OUT/'footprints-verified.png')
r.footprints.erode(60.,1.)
r.draw(pos,lookback,90.,weather(90),travel,0.,0.)
faded=pixels().astype(float)
metrics['footprint_error_before_erosion']=float(np.mean(np.abs(prints-clean)))
metrics['footprint_error_after_erosion']=float(np.mean(np.abs(faded-clean)))
assert metrics['footprint_error_after_erosion']<metrics['footprint_error_before_erosion']*.7

# Motion clips use the actual production renderer; cuts between times are explicit.
r.particle_count=r.particles.count
r.resize((1280,800),1.)
encoder=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','1280x800','-framerate','30','-i','pipe:0','-an','-c:v','libx264','-preset','fast','-crf','17','-pix_fmt','yuv420p',str(OUT/'Snow-v3-weather.mp4')],stdin=subprocess.PIPE)
motion=[]
for start,pitch,yaw in [(42.,-.16,-.12),(650.,.10,-.12),(1440.,.22,.38)]:
    r.particles.reset(pos)
    travel=np.zeros(2,dtype='f4')
    for i in range(90):r.particles.update(pos,start-1.5+i/60,1/60)
    for i in range(150):
        t=start+i/30;g,w=wind_state(t);travel+=w/30
        r.draw(pos,camera_basis(yaw+math.sin(i/150)*.035,pitch),t,g,travel,0.,1/30)
        a=pixels()
        if i in [0,8]:motion.append(a.copy())
        encoder.stdin.write(a[::-1].tobytes())
        pygame.event.pump()
encoder.stdin.close();assert encoder.wait()==0
metrics['gust_motion_pixels_over_8_267ms']=float(np.mean(np.max(np.abs(motion[0].astype(float)-motion[1]),axis=2)>8))
assert metrics['gust_motion_pixels_over_8_267ms']>.01
(OUT/'render-checks.json').write_text(json.dumps(metrics,indent=2))
print(json.dumps(metrics,indent=2))
pygame.quit()
