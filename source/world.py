"""Small, deterministic environmental model. Artistic scales, not a forecast model.

See Research notes.txt for observations, equations, references and approximations.
"""
import math
import sys
from pathlib import Path
from dataclasses import dataclass
import numpy as np


def smooth(a, b, x):
    q = np.clip((x-a)/(b-a), 0., 1.)
    return q*q*(3.-2.*q)


def _hash(i):
    return (math.sin(i*127.1+311.7)*43758.5453) % 1.


def slow_noise(t):
    i = math.floor(t)
    f = t-i
    f = f*f*(3.-2.*f)
    return _hash(i)*(1.-f)+_hash(i+1)*f


def weather(t):
    """Irregular fronts with a short rise, long tail, and calm gaps."""
    pulse = 0.
    block = math.floor(t/110.)
    for k in range(block-1, block+2):
        centre = k*110.+42.+_hash(k+21)*35.
        width = (7.+_hash(k+7)*5.) if t<centre else (17.+_hash(k+8)*14.)
        pulse += (.64+.24*_hash(k+3))*math.exp(-((t-centre)/width)**2)
    return min(1., .035+.21*slow_noise(t/79.+3.)**2+pulse+
               .045*slow_noise(t/6.3+19.))


@dataclass(frozen=True)
class WeatherState:
    gust: float
    wind: np.ndarray
    storm: float


class WeatherField:
    """Shared large-scale air motion, sampled by particles, surface drift and audio."""
    @staticmethod
    def sample(t,storm=0.):
        g=weather(t)*(1.-storm)+storm*(.67+.28*slow_noise(t/13.+17.))
        angle=.25+1.1*(slow_noise(t/91.+51.)-.5)+.55*(slow_noise(t/19.+11.)-.5)
        speed=.30+7.8*g*g
        return WeatherState(g,np.array([math.cos(angle)*speed,math.sin(angle)*speed],dtype='f4'),storm)


def wind_state(t,storm=0.):
    state=WeatherField.sample(t,storm)
    return state.gust,state.wind


@dataclass(frozen=True)
class SnowSpecies:
    name: str
    radius_min: float
    radius_max: float
    span: float
    settling_min: float
    settling_max: float
    drag: float


SNOW_SPECIES=(SnowSpecies('surface grains',.005,.014,48.,.14,.44,6.),
              SnowSpecies('suspended crystals',.007,.021,36.,.14,.44,3.6),
              SnowSpecies('falling aggregates',.018,.040,22.,.42,.87,1.5))


def sun_state(t):
    # 6 degrees above the horizon to -18 over 24 minutes, then a long polar night.
    # Time is deliberately compressed; no sudden automatic return to daylight.
    phase = min(1., max(0., t)/1440.)
    elevation = math.radians(6.-24.*phase)
    azimuth = -.278+.26*phase
    sun = np.array([math.sin(azimuth)*math.cos(elevation), math.sin(elevation),
                    math.cos(azimuth)*math.cos(elevation)], dtype='f4')
    daylight = float(smooth(-.12, .045, sun[1]))
    stars = float(1.-smooth(-.25, -.065, sun[1]))
    return sun, daylight, stars


_landscape=None

def landscape_data():
    global _landscape
    if _landscape is None:
        root=Path(getattr(sys,'_MEIPASS',Path(__file__).resolve().parent))
        _landscape=np.load(root/'assets'/'textures'/'landscape.npy')
    return _landscape

def landscape_sample(x,z,channels=0):
    a=landscape_data();n=a.shape[0]
    fx=np.asarray(x)*n/512.-.5;fz=np.asarray(z)*n/512.-.5
    ix=np.floor(fx).astype(int);iz=np.floor(fz).astype(int)
    ax=fx-ix;az=fz-iz
    if isinstance(channels,slice):ax=ax[...,None];az=az[...,None]
    return ((a[iz%n,ix%n,channels]*(1-ax)+a[iz%n,(ix+1)%n,channels]*ax)*(1-az)+
            (a[(iz+1)%n,ix%n,channels]*(1-ax)+a[(iz+1)%n,(ix+1)%n,channels]*ax)*az)

def dune_height(x,z):
    """Same metre-valued, texel-centred terrain sampler used by terrain.glsl."""
    return landscape_sample(x,z)


def dune_gradient(x, z):
    return landscape_sample(x,z,slice(1,3))


class SceneCycle:
    """Manual conditions, with continuous and interruptible transitions."""
    labels=('Low sun','Cold rain','Night','Blizzard')
    times=(0.,450.,1440.,1440.)
    duration=24.
    def __init__(self,time=0.,state=None):
        self.index=0 if state is None else state
        self.time=self.times[self.index];self.storm=float(self.index==3);self.rain=float(self.index==1)
        self.manual=True;self.progress=1.;self.origin=(self.time,self.storm,self.rain)
    def cycle(self):self.select((self.index+1)%4)
    def select(self,index):
        if index not in range(4):raise ValueError('Unknown weather state')
        if self.index==index:return
        self.index=index;self.origin=(self.time,self.storm,self.rain);self.progress=0.
    def update(self,dt):
        if self.progress<1:
            self.progress=min(1.,self.progress+max(0.,dt)/self.duration)
            f=self.progress*self.progress*(3.-2.*self.progress)
            self.time=self.origin[0]*(1-f)+self.times[self.index]*f
            self.storm=self.origin[1]*(1-f)+float(self.index==3)*f
            self.rain=self.origin[2]*(1-f)+float(self.index==1)*f


def curl_field(p, t):
    """Analytic curl of three smooth vector potentials at three spatial scales.

    The unmodified field is divergence-free. Terrain deflection below is an
    artistic boundary approximation and does not retain that exact property.
    """
    out = np.zeros_like(p)
    for scale, amp, offset in ((11.,1.25,0.), (3.7,.63,5.7), (1.15,.25,13.1)):
        x,y,z = (p/scale+offset).T
        tick = t*(.24/math.sqrt(scale))
        out[:,0] += amp*(-np.sin(x-.27*tick)*np.sin(y+.19*tick)-np.cos(z+.31*tick)*np.cos(x+.23*tick))
        out[:,1] += amp*(-np.sin(y+.4*tick)*np.sin(z-.3*tick)-np.cos(x-.27*tick)*np.cos(y+.19*tick))
        out[:,2] += amp*(-np.sin(z+.31*tick)*np.sin(x+.23*tick)-np.cos(y+.4*tick)*np.cos(z-.3*tick))
    return out


class SnowParticles:
    """Persistent particles with inertia, settling, saltation and terrain contact."""
    def __init__(self, count=18000, seed=731):
        self.count=count
        self.storm=0.
        self.ground=dune_height
        self.rng=np.random.default_rng(seed)
        self.kind=self.rng.random(count).astype('f4')
        self.salt=self.kind<.42
        self.fresh=self.kind>.64
        self.species=np.where(self.salt,0,np.where(self.fresh,2,1))
        self.random=self.rng.random((count,4)).astype('f4')
        self.positions=np.zeros((count,3),dtype='f4')
        self.velocity=np.zeros_like(self.positions)
        self.initialized=False
        self.sim_time=None
        self.remainder=0.
        self.contact_count=0
        self.packed=np.zeros((count,12),dtype='f4')
        lo=np.array([s.radius_min for s in SNOW_SPECIES])[self.species]
        hi=np.array([s.radius_max for s in SNOW_SPECIES])[self.species]
        self.packed[:,6]=lo+(hi-lo)*self.random[:,0]
        # Tiles 0-3 fractured grains; 4-7 plates/columns; 8-15 asymmetrical aggregates.
        self.packed[:,7]=np.where(self.salt, np.floor(self.random[:,1]*4),
                                  np.where(self.fresh,12+np.floor(self.random[:,1]*4),4+np.floor(self.random[:,1]*4)))
        # A few intact dendrites among mostly irregular, multi-crystal aggregates.
        dendrites=self.kind>.97
        self.packed[dendrites,7]=8+np.floor(self.random[dendrites,1]*4)
        self.packed[:,8]=self.random[:,2]*math.tau
        self.packed[:,9]=self.kind
        self.packed[:,10]=self.random[:,3]
        self.packed[:,11]=1.

    def reset(self, camera):
        p=self.positions
        self.span=np.array([s.span for s in SNOW_SPECIES],dtype='f4')[self.species]
        p[:,0]=camera[0]+(self.rng.random(self.count)-.5)*self.span
        p[:,2]=camera[2]+(self.rng.random(self.count)-.5)*self.span
        floor=self.ground(p[:,0],p[:,2])
        h=np.where(self.salt,self.rng.uniform(.02,.45,self.count),self.rng.uniform(.1,13,self.count))
        p[:,1]=floor+h
        self.velocity[:]=0
        self.initialized=True
        self.sim_time=None
        self.remainder=0.

    def update(self, camera, t, dt):
        if not self.initialized:self.reset(camera)
        if dt<=0:return
        # Fixed 60 Hz accumulator: a 16.8 ms frame must not double the simulation work.
        if self.sim_time is None:self.sim_time=t-dt
        self.remainder+=dt
        steps=int((self.remainder+1e-9)*60)
        for k in range(steps):
            self.sim_time+=1/60
            self._step(camera,self.sim_time,1/60)
        self.remainder-=steps/60
        self.packed[:,:3]=self.positions
        self.packed[:,3:6]=self.velocity

    def _step(self,camera,t,dt):
        p=self.positions
        g,wind=wind_state(t,self.storm)
        floor=self.ground(p[:,0],p[:,2])
        h=np.maximum(.01,p[:,1]-floor)
        turbulence=curl_field(p-np.array([t*.37,0.,t*.09],dtype='f4'),t)*(.18+g*1.35)
        # Log-shaped wind shear; grains at the surface are slower than suspended snow.
        shear=np.clip(np.log1p(h*8.)/2.8,.12,1.25)
        target=turbulence
        target[:,0]+=wind[0]*shear
        target[:,2]+=wind[1]*shear
        gradient=dune_gradient(p[:,0],p[:,2])
        slope=gradient[:,0]*wind[0]+gradient[:,1]*wind[1]
        target[:,1]=target[:,1]*smooth(.02,.8,h)+slope*np.exp(-h*.65)*.7
        lo=np.array([s.settling_min for s in SNOW_SPECIES])[self.species]
        hi=np.array([s.settling_max for s in SNOW_SPECIES])[self.species]
        target[:,1]-=lo+(hi-lo)*self.random[:,0]
        drag=np.array([s.drag for s in SNOW_SPECIES])[self.species]
        self.velocity+=(target-self.velocity)*(1.-np.exp(-dt*drag[:,None]))
        self.velocity[self.salt,1]-=7.5*dt
        # Independent flutter stays small; regional curl remains the dominant motion.
        flutter=np.sin(t*(1.4+self.random[:,0]*2)+self.random[:,2]*19.)
        self.velocity[:,0]+=flutter*.06*dt
        p+=self.velocity*dt
        floor=self.ground(p[:,0],p[:,2])
        contact=p[:,1]<floor+.018
        self.contact_count+=int(np.count_nonzero(contact))
        bounce=contact & self.salt
        p[bounce,1]=floor[bounce]+.02
        self.velocity[bounce,1]=(.23+g*(.5+self.random[bounce,1]*1.35))
        respawn=contact & ~self.salt
        p[respawn,1]=floor[respawn]+np.where(self.fresh[respawn],10.+self.random[respawn,1]*3.,.3+self.random[respawn,1]*5.)
        self.velocity[respawn,1]=-.2
        # Recycle only outside the faded draw volume; no visible teleport at edges.
        p[:,0]=camera[0]+(p[:,0]-camera[0]+self.span*.5)%self.span-self.span*.5
        p[:,2]=camera[2]+(p[:,2]-camera[2]+self.span*.5)%self.span-self.span*.5
        too_high=p[:,1]>floor+15.
        p[too_high,1]=floor[too_high]+.1
        self.packed[:,11]=np.where(self.salt,.2+.8*float(smooth(.08,.55,g)),.85+.15*self.storm)


class Footprints:
    """A local 32 m rolling imprint map; wind fills the shallow impressions."""
    size=768
    span=32.
    def __init__(self):
        self.height=np.zeros((self.size,self.size),dtype='f4')
        self.center=np.zeros(2,dtype='f4')
        self.count=0
        self.decay=1.
        self.dirty=True

    def _flush_decay(self):
        if self.decay<1.:
            self.height*=self.decay
            self.decay=1.
            self.dirty=True

    def follow(self,pos):
        delta=np.asarray(pos)-self.center
        shift=np.where(np.abs(delta)>4.,np.round(delta*self.size/self.span),0).astype(int)
        if not shift.any():return
        self._flush_decay()
        sx,sz=shift
        self.height=np.roll(self.height,(-sz,-sx),axis=(0,1))
        if abs(sx)>=self.size or abs(sz)>=self.size:self.height[:]=0
        else:
            if sx>0:self.height[:,-sx:]=0
            elif sx<0:self.height[:,:-sx]=0
            if sz>0:self.height[-sz:,:]=0
            elif sz<0:self.height[:-sz,:]=0
        self.center+=shift*self.span/self.size
        self.dirty=True

    def stamp(self,x,z,yaw,foot,softness):
        self.follow([x,z])
        self._flush_decay()
        side=.105 if foot else -.105
        x+=math.cos(yaw)*side;z-=math.sin(yaw)*side
        cx=(x-self.center[0])/self.span*self.size+self.size/2
        cz=(z-self.center[1])/self.span*self.size+self.size/2
        radius=8
        x0=max(0,int(cx)-radius);x1=min(self.size,int(cx)+radius+1)
        z0=max(0,int(cz)-radius);z1=min(self.size,int(cz)+radius+1)
        zz,xx=np.mgrid[z0:z1,x0:x1]
        xx=(xx+.5-cx)*self.span/self.size;zz=(zz+.5-cz)*self.span/self.size
        across=xx*math.cos(yaw)-zz*math.sin(yaw)
        along=xx*math.sin(yaw)+zz*math.cos(yaw)
        shape=np.sqrt((across/.075)**2+(along/.155)**2)
        imprint=(1.-smooth(.62,1.,shape))*(.30+softness*.7)
        # Raised lip is encoded in the shader from the imprint derivative.
        self.height[z0:z1,x0:x1]=np.maximum(self.height[z0:z1,x0:x1],imprint)
        self.count+=1;self.dirty=True

    def erode(self,dt,gust):
        if not self.count:return
        self.height*=math.exp(-dt*(.0015+.024*gust**2))
        self.dirty=True

    def erode_gpu(self,dt,gust):
        """O(1) erosion via GPU scalar multiplier; avoids 2.36 MB per-frame uploads."""
        if not self.count or dt<=0:return
        self.decay*=math.exp(-dt*(.0015+.024*gust**2))
        if self.decay<.05:self._flush_decay()
