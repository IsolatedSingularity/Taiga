"""Production rendering scenarios and environmental behavior evidence."""
import json
from pathlib import Path
import numpy as np
import pygame
from snow import Renderer,camera_basis
from world import wind_state,weather,sun_state

OUT=Path(__file__).resolve().parents[1]/'weather-v3-qa'
OUT.mkdir(exist_ok=True)

def context():
    pygame.init()
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION,3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION,3)
    pygame.display.set_mode((1920,1200),pygame.OPENGL|pygame.DOUBLEBUF)
    pygame.display.set_caption('Snow - visual verification')
    return Renderer((1920,1200),1.)

if __name__=='__main__':
    r=context()
    reports={}
    for name,t,yaw,pitch in [('sunset',0.,-.12,-.10),('gust',64.,-.12,-.10),('sky',160.,-.12,.43),
                              ('twilight',660.,-.12,.10),('night',1440.,.38,.20),('footprints',100.,3.14,-.60)]:
        pos=np.array([0.,float(r.ground(0.,0.))+1.68,0.],dtype='f4')
        if name=='footprints':
            for i in range(14):r.footprints.stamp(0.,-i*.65,0.,i%2,.7)
        r.particles.reset(pos)
        travel=np.zeros(2,dtype='f4')
        for i in range(120):
            ti=t-2.+i/60
            g,w=wind_state(ti);travel+=w/60
            r.particles.update(pos,ti,1/60)
        query=r.ctx.query(time=True)
        with query:r.draw(pos,camera_basis(yaw,pitch),t,weather(t),travel,0.,0.)
        r.ctx.finish()
        r.screenshot(OUT/(name+'.png'))
        reports[name]={'sun_elevation':float(np.rad2deg(np.arcsin(sun_state(t)[0][1]))),'gust':weather(t),'gpu_ms':query.elapsed/1e6}
        pygame.event.pump();pygame.display.flip()
    (OUT/'scenarios.json').write_text(json.dumps(reports,indent=2))
    print(json.dumps(reports,indent=2))
    pygame.quit()
