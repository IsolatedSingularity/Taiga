"""Small, deterministic environmental model. Artistic scales, not a forecast model.

See Research notes.txt for observations, equations, references and approximations.
"""
import math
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


def wind_state(t):
    g = weather(t)
    angle = .25+1.1*(slow_noise(t/91.+51.)-.5)+.55*(slow_noise(t/19.+11.)-.5)
    speed = .30+7.8*g*g
    return g, np.array([math.cos(angle)*speed, math.sin(angle)*speed], dtype='f4')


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


def dune_height(x, z):
    """Matches terrain.glsl exactly: metres, broad deposits plus longitudinal ridges."""
    u = .94*x+.342*z
    v = -.342*x+.94*z
    broad = .42*np.sin(.041*u+.35*np.sin(.025*v))+.23*np.sin(.067*v+.022*u)
    p = .27*u+1.3*np.sin(.10*v)+.48*np.sin(.043*v+.017*u)
    dune = (.48+.23*np.sin(.047*v+1.))*(np.sin(p)+.27*np.sin(2.*p+.8))
    ridge = (.5+.5*np.sin(3.65*v+.90*np.sin(.33*u)))**4
    return broad+dune+.045*ridge*(.20+.80*np.sin(.13*u+.31*v+2.)**2)


def dune_gradient(x, z):
    e = .04
    return np.stack([(dune_height(x+e,z)-dune_height(x-e,z))/(2*e),
                     (dune_height(x,z+e)-dune_height(x,z-e))/(2*e)], axis=-1)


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
    def __init__(self, count=8400, seed=731):
        self.count=count
        self.ground=dune_height
        self.rng=np.random.default_rng(seed)
        self.kind=self.rng.random(count).astype('f4')
        self.salt=self.kind<.42
        self.fresh=self.kind>.79
        self.random=self.rng.random((count,4)).astype('f4')
        self.positions=np.zeros((count,3),dtype='f4')
        self.velocity=np.zeros_like(self.positions)
        self.initialized=False
        self.sim_time=None
        self.remainder=0.
        self.contact_count=0
        self.packed=np.zeros((count,12),dtype='f4')
        self.packed[:,6]=np.where(self.salt,.005+self.random[:,0]*.009,
                                  np.where(self.fresh,.013+self.random[:,0]*.017,.005+self.random[:,0]*.012))
        # Tiles 0-3 fractured grains; 4-7 plates/columns; 8-15 asymmetrical aggregates.
        self.packed[:,7]=np.where(self.salt, np.floor(self.random[:,1]*4),
                                  np.where(self.fresh,8+np.floor(self.random[:,1]*8),4+np.floor(self.random[:,1]*4)))
        self.packed[:,8]=self.random[:,2]*math.tau
        self.packed[:,9]=self.kind
        self.packed[:,10]=self.random[:,3]
        self.packed[:,11]=1.

    def reset(self, camera):
        p=self.positions
        self.span=np.where(self.salt,60.,np.where(self.fresh,26.,40.)).astype('f4')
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
        g,wind=wind_state(t)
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
        target[:,1]-=np.where(self.fresh,.42+self.random[:,0]*.45,.14+self.random[:,0]*.30)
        drag=np.where(self.salt,6.,np.where(self.fresh,1.5,3.6))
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
        self.packed[:,11]=np.where(self.salt,float(smooth(.12,.55,g)),1.)


class Footprints:
    """A local 32 m rolling imprint map; wind fills the shallow impressions."""
    size=768
    span=32.
    def __init__(self):
        self.height=np.zeros((self.size,self.size),dtype='f4')
        self.center=np.zeros(2,dtype='f4')
        self.count=0
        self.dirty=True

    def follow(self,pos):
        delta=np.asarray(pos)-self.center
        shift=np.where(np.abs(delta)>4.,np.round(delta*self.size/self.span),0).astype(int)
        if not shift.any():return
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
