"""OpenGL 3.3 transform-feedback implementation of the reference particle model."""
from pathlib import Path
import sys
import numpy as np
import moderngl
from world import SnowParticles,wind_state

ROOT=Path(getattr(sys,'_MEIPASS',Path(__file__).resolve().parent))

class GpuSnowParticles:
    def __init__(self,ctx,ground,snow_texture,landscape_texture,count=18000,seed=731):
        self.ctx=ctx;self.count=count;self.ground=ground
        self.reference=SnowParticles(count,seed);self.reference.ground=ground
        self.snow=snow_texture;self.landscape=landscape_texture
        self.storm=0.;self.biome_id=-1;self.initialized=False;self.sim_time=None;self.remainder=0.;self.index=0
        sdir=ROOT/'shaders'
        source=(sdir/'snow_step.vert').read_text(encoding='utf-8-sig').replace('#include "terrain.glsl"',(sdir/'terrain.glsl').read_text(encoding='utf-8-sig')).replace('#include "biome_terrain.glsl"',(sdir/'biome_terrain.glsl').read_text(encoding='utf-8-sig'))
        self.program=ctx.program(vertex_shader=source,varyings=['next_position','next_velocity','next_shape','next_character','next_contacts'])
        self.program['snow']=0;self.program['landscape']=8;self.program['biomeId']=-1
        self.buffers=[ctx.buffer(reserve=count*13*4) for _ in range(2)]
        self.random=ctx.buffer(self.reference.random.tobytes())
        self.vaos=[ctx.vertex_array(self.program,[(b,'3f 3f 3f 3f 1f','position','velocity','shape','character','contacts'),(self.random,'4f','variation')]) for b in self.buffers]

    def reset(self,camera):
        self.reference.reset(camera)
        data=np.zeros((self.count,13),dtype='f4')
        data[:,:12]=self.reference.packed
        data[:,:3]=self.reference.positions;data[:,3:6]=self.reference.velocity
        self.buffers[0].write(data.tobytes());self.index=0
        self.initialized=True;self.sim_time=None;self.remainder=0.

    def update(self,camera,t,dt):
        if not self.initialized:self.reset(camera)
        if dt<=0:return
        if self.sim_time is None:self.sim_time=t-dt
        self.snow.use(0);self.landscape.use(8)
        self.remainder+=dt;steps=int((self.remainder+1e-9)*60)
        for _ in range(steps):
            self.sim_time+=1/60
            gust,wind=wind_state(self.sim_time,self.storm)
            p=self.program;p['camera']=tuple(camera);p['time']=self.sim_time
            p['gust']=gust;p['wind']=tuple(wind);p['dt']=1/60;p['storm']=self.storm;p['biomeId']=self.biome_id
            self.vaos[self.index].transform(self.buffers[1-self.index],mode=moderngl.POINTS,vertices=self.count)
            self.index=1-self.index
        self.remainder-=steps/60

    def snapshot(self):
        return np.frombuffer(self.buffers[self.index].read(),dtype='f4').reshape(self.count,13).copy()

    @property
    def contact_count(self):
        return int(self.snapshot()[:,12].sum())
