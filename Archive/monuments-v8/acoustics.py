"""Bounded geometric early reflections. An artistic acoustic approximation.

Deterministic rays against the live CSG and terrain, material filtering, travel
at 343 m/s and a sparse diffuse tail. No external audio engine or mod code.
"""
import math,time
import numpy as np
from landmarks import ANCHOR_XZ,distances,parameters
SPEED_OF_SOUND=343.
class AcousticProbe:
    def __init__(self):
        self.paths=[];self.enclosure=0.;self.occluded=False;self.updates=0
    def sample(self,pos,profile,base,ground,yaw):
        p=np.asarray(pos,dtype=float)-[ANCHOR_XZ[0],base,ANCHOR_XZ[1]]
        count=20;i=np.arange(count);elevation=-.23+(i%5)*.26;angles=i*2.3999632297
        dirs=np.column_stack([np.sin(angles)*np.sqrt(1-elevation**2),elevation,np.cos(angles)*np.sqrt(1-elevation**2)])
        travel=np.full(count,.15);alive=np.ones(count,bool);hit=np.zeros(count,bool);snow=np.zeros(count,bool)
        for iteration in range(96):
            if iteration%12==0:time.sleep(0)
            q=p+dirs*travel[:,None];walls=distances(q,profile)
            terrain=q[:,1]+base-ground(q[:,0]+ANCHOR_XZ[0],q[:,2]+ANCHOR_XZ[1])
            d=np.minimum(walls,terrain);new=alive&(d<.08)
            hit|=new;snow|=new&(terrain<walls);alive&=~new
            travel+=np.where(alive,np.maximum(.035,d*.62),0.)
            alive&=travel<760.
            if not alive.any():break
        paths=[]
        for k in np.flatnonzero(hit):
            # Very local reflections merge perceptually with the dry sound.
            delay=max(.017,min(4.5,2*float(travel[k])/SPEED_OF_SOUND))
            wall_gain=.14 if snow[k] else .80
            gain=wall_gain/(1+travel[k]*.014)
            pan=math.sin(float(angles[k])-yaw)
            paths.append((delay,gain,pan,.10 if snow[k] else .70))
        self.paths=sorted(paths,key=lambda v:v[0])[:14]
        self.enclosure=float(np.mean(hit&~snow))
        w,d,h,*_=parameters(profile)
        # Test line-of-sight to the nearest exposed core facade/oculus, not inside solid concrete.
        sx=max(-(w-30.),min(w-30.,float(p[0])))
        sz=-d-2. if p[2]<-d else (d+2. if p[2]>d else max(-(d-32.),min(d-32.,float(p[2]))))
        source=np.array([sx,min(95.,h*.35),sz])
        samples=p+(source-p)*np.linspace(.05,.92,24)[:,None]
        self.occluded=bool(np.any(distances(samples,profile)<-.05));self.updates+=1
        return self

def reflected_pcm(dry,paths,rate=44100):
    """Reflect the actual dry footfall. All taps share a strict amplitude budget."""
    dry=np.asarray(dry,dtype=float)
    if dry.ndim==1:dry=np.column_stack([dry,dry])
    if not len(dry) or not paths:return np.zeros((1,2),dtype='int16')
    mono=dry.mean(axis=1)
    kernel=np.exp(-np.arange(64)/9.);kernel/=kernel.sum()
    dull=np.convolve(mono,kernel,mode='full')[:len(mono)]
    n=int((max(p[0] for p in paths)+.75)*rate)+len(mono)
    result=np.zeros((n,2),dtype=float);total=sum(p[1] for p in paths)
    for j,(delay,gain,pan,hf) in enumerate(paths):
        signal=(mono*hf+dull*(1-hf))*gain/max(total,1.)*.66
        start=round(delay*rate)
        stereo=np.array([math.sqrt((1-pan*.8)/2),math.sqrt((1+pan*.8)/2)])
        result[start:start+len(mono)]+=signal[:,None]*stereo
        # Sparse, filtered diffusion follows each measured early return.
        for k in range(1,5):
            off=start+round((.029*k*k+.013*j)*rate)
            result[off:off+len(mono)]+=dull[:,None]*stereo*gain/max(total,1.)*(.10*.55**k)
    result[-256:]*=np.linspace(1,0,256)[:,None]
    # Bounded normalization is independent of the user's volume control.
    peak=np.max(abs(result));result*=min(1.,.24/max(peak,1e-12))
    return np.ascontiguousarray(np.round(result*32767).astype('int16'))
