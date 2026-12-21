"""Cardinal exterior review of each final profile, using the production renderer."""
import os
os.environ['SDL_AUDIODRIVER']='dummy'
from pathlib import Path
import math,json
import numpy as np
import pygame
from PIL import Image,ImageDraw
from snow import Renderer,ROOT,camera_basis
from world import SceneCycle,wind_state
from landmarks import PROFILES,ANCHOR_XZ
OUT=ROOT/'validation/v8'
pygame.init();pygame.display.set_mode((1280,800),pygame.OPENGL|pygame.DOUBLEBUF|pygame.HIDDEN,vsync=0)
r=Renderer((1280,800),1.);report=[]
for state in range(4):
 cycle=SceneCycle(state=state);r.landmark_state=state;r.landmark_profile=PROFILES[state];r.rain=cycle.rain
 for side in range(4):
  angle=side*math.pi/2
  pos=np.array([ANCHOR_XZ[0]+math.sin(angle)*1050,0,ANCHOR_XZ[1]-math.cos(angle)*1050],dtype='f4')
  pos[1]=r.ground(pos[0],pos[2])+1.68;r.particles.reset(pos)
  gust,wind=wind_state(45,cycle.storm)
  for frame in range(8):r.draw(pos,camera_basis(-angle,.36),45+frame/60,gust,wind*45,0,1/60,cycle.time,cycle.storm)
  name=f'cardinal-{state}-{side}.png';r.screenshot(OUT/name);report.append({'state':state,'side':side,'file':name})
canvas=Image.new('RGB',(1280,864));draw=ImageDraw.Draw(canvas)
for row in report:
 x=row['side']*320;y=row['state']*216
 canvas.paste(Image.open(OUT/row['file']).resize((320,200)),(x,y+16));draw.text((x+5,y+2),f"Condition {row['state']} / side {row['side']}",fill='white')
canvas.save(OUT/'cardinal-review.png');(OUT/'cardinal-review.json').write_text(json.dumps(report,indent=2));pygame.quit()
print('Saved 16 production exterior views from all four cardinal directions.')
