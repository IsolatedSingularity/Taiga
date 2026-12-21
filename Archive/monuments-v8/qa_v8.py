"""Production renders and CPU/GPU validation of current and intermediate geometry."""
import os
os.environ['SDL_AUDIODRIVER']='dummy'
from pathlib import Path
import json,math,time
import numpy as np
import pygame,moderngl
from PIL import Image,ImageDraw
from snow import Renderer,camera_basis,ROOT,Audio
from landmarks import PROFILES,ANCHOR_XZ,distances,covered_overhead
from world import SceneCycle,wind_state
from sky_control import FieldUI
from preferences import DEFAULTS
OUT=ROOT/'validation/v8';OUT.mkdir(exist_ok=True)
pygame.init();pygame.display.set_mode((1280,800),pygame.OPENGL|pygame.DOUBLEBUF|pygame.HIDDEN,vsync=0)
r=Renderer((1280,800),1);report={'geometry':[],'views':[]}
points=np.random.default_rng(8801).uniform([-560,-100,-530],[560,860,530],(2048,3)).astype('f4')
vs=chr(10).join(['#version 330','in vec3 point;out float value;out float cover;',(ROOT/'landmarks.glsl').read_text(),'void main(){value=landmarkLocal(point);cover=coveredOverhead(point);gl_Position=vec4(0.);}'])
p=r.ctx.program(vertex_shader=vs,varyings=['value','cover']);buf=r.ctx.buffer(points.tobytes());o=r.ctx.buffer(reserve=len(points)*8);v=r.ctx.simple_vertex_array(p,buf,'point')
for a,b,f in [(0,0,0),(1,1,0),(2,2,0),(3,3,0),(0,3,.125),(0,3,.5),(1,2,.5),(2,0,.875)]:
 profile=PROFILES[a]*(1-f)+PROFILES[b]*f;p['structureA']=tuple(profile[:4]);p['structureB']=tuple(profile[4:]);v.transform(o,mode=moderngl.POINTS,vertices=len(points))
 data=np.frombuffer(o.read(),dtype='f4').reshape(-1,2);expected=distances(points,profile)
 error=float(np.max(abs(data[:,0]-expected)));cover=np.array([covered_overhead(q,profile) for q in points]);assert np.array_equal(cover,data[:,1])
 # A 0.2 mm shared-geometry budget at the new 1 km spatial scale.
 assert error<.0002,(a,b,f,error)
 report['geometry'].append({'from':a,'to':b,'fraction':f,'max_error_m':error,'cover_matches':True})
voice=Audio();ui=FieldUI(ROOT)
def draw(name,state,local,yaw,pitch,profile=None,prints=False):
 c=SceneCycle(state=state);r.landmark_state=state;r.landmark_profile=PROFILES[state] if profile is None else profile;r.rain=c.rain
 pos=np.array([ANCHOR_XZ[0]+local[0],0,ANCHOR_XZ[1]+local[1]],dtype='f4');pos[1]=r.ground(pos[0],pos[2])+1.68
 r.particles.reset(pos);r.footprints.follow(pos[[0,2]]);r.footprints.height[:]=0;r.footprints.dirty=True
 if prints:
  for k in range(12):r.footprints.stamp(pos[0]+math.sin(yaw)*k*.60,pos[2]+math.cos(yaw)*k*.60,yaw,k%2,.78)
 g,wind=wind_state(45,c.storm)
 for i in range(12):r.draw(pos,camera_basis(yaw,pitch),45+i/60,g,wind*45,0,1/60,c.time,c.storm)
 r.interface(ui,c,DEFAULTS,voice);r.screenshot(OUT/f'{name}.png');report['views'].append(name)
for state in range(4):
 draw(f'overview-{state}',state,(200,-800),-.26,.37)
 draw(f'entry-{state}',state,(0,-PROFILES[state,1]-18),0,.35)
 draw(f'interior-{state}',state,(30,-180),.4,.44)
 draw(f'material-{state}',state,(16,-PROFILES[state,1]-2.2),0,.04)
 draw(f'footprints-{state}',state,(0,-PROFILES[state,1]-70),0,-.75,prints=True)
# Independent production-pixel/depth verification of footprint deformation.
r.particle_count=0;r.landmark_profile=PROFILES[0];r.landmark_state=0;r.rain=0.
pos=np.array([ANCHOR_XZ[0],0,ANCHOR_XZ[1]-420],dtype='f4');pos[1]=r.ground(pos[0],pos[2])+1.68
r.footprints.follow(pos[[0,2]]);r.footprints.height[:]=0;r.footprints.dirty=True
r.draw(pos,camera_basis(0,-.75),45,.12,np.zeros(2),0,0,0,0)
clean=np.frombuffer(r.ctx.screen.read(components=3,alignment=1),dtype='u1').astype(float)
clean_depth=np.frombuffer(r.depth.read(),dtype='f4').copy()
for k in range(12):r.footprints.stamp(pos[0],pos[2]+k*.6,0,k%2,.78)
r.draw(pos,camera_basis(0,-.75),45,.12,np.zeros(2),0,0,0,0)
marked=np.frombuffer(r.ctx.screen.read(components=3,alignment=1),dtype='u1').astype(float)
marked_depth=np.frombuffer(r.depth.read(),dtype='f4').copy()
changed=float(np.mean(np.max(abs(marked-clean).reshape(-1,3),axis=1)>8))
depth_delta=float(np.max(abs(marked_depth-clean_depth)))
assert changed>.0001 and depth_delta>.01,(changed,depth_delta)
report['footprint_pixels']={'changed_fraction':changed,'max_ray_depth_difference_m':depth_delta}
r.particle_count=r.particles.count
for k,f in enumerate((0.,.25,.5,.75,1.)):
 draw(f'morph-{k}',0,(200,-800),-.26,.37,PROFILES[0]*(1-f)+PROFILES[3]*f)
for size in ((640,480),(800,600),(1920,1200)):
 pygame.display.set_mode(size,pygame.OPENGL|pygame.HIDDEN,vsync=0);r.resize(size,1.)
 draw(f'ui-{size[0]}',0,(0,-550),0,.42)
canvas=Image.new('RGB',(1280,1000));d=ImageDraw.Draw(canvas)
for state in range(4):
 for j,prefix in enumerate(('overview','entry','interior','material','footprints')):
  im=Image.open(OUT/f'{prefix}-{state}.png').resize((320,200));canvas.paste(im,(state*320,j*200));d.text((state*320+5,j*200+4),f'{prefix} / {state}',fill='white')
canvas.save(OUT/'review-sheet.png')
(OUT/'geometry-render.json').write_text(json.dumps(report,indent=2));pygame.quit();print(json.dumps(report,indent=2))
