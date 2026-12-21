"""One inhabitable, continuously reconfigured concrete complex. All lengths in metres.

The same eight profile parameters and CSG operations are used in landmarks.glsl.
The permanent ground-level cruciform passage remains open during every morph.
"""
from __future__ import annotations
import math
import numpy as np
ANCHOR_XZ=(-58.,28.)
NAMES=('Abutment','Cistern','Crown','Organ')
# core half-width/depth, height, oculus radius, crown radius/height, wing height, drum radius
PROFILES=np.array([[220,300,500,112,325,430,270,68],
                   [252,350,570,162,370,335,390,94],
                   [235,330,610,185,412,628,290,62],
                   [270,380,720,92,350,540,540,87]],dtype=float)
MORPH_SECONDS=24.
BOUNDS=np.array([570.,860.,540.])
def parameters(state):
    return PROFILES[int(state)] if np.ndim(state)==0 else np.asarray(state,dtype=float)
def box(p,b):
    q=np.abs(p)-np.asarray(b)
    return np.linalg.norm(np.maximum(q,0),axis=-1)+np.minimum(np.max(q,axis=-1),0)
def distances(points,state):
    p=np.asarray(points,dtype=float); x,y,z=np.moveaxis(p,-1,0)
    w,d,h,a,r,ry,wh,dr=parameters(state)
    core=box(p-np.array([0,(h-80)/2,0]),[w,(h+80)/2,d])
    hollow=box(p-np.array([0,(h-142)/2,0]),[w-26,(h+58)/2,d-28])
    core=np.maximum(core,-hollow)
    # The enormous upper opening is distinct from the small walking entrance.
    arch=(np.hypot(x/a,(y-h*.54)/(h*.29))-1)*min(a,h*.29)
    core=np.maximum(core,-arch)
    vent=box(np.stack([np.abs(x)-(w-56),y-h*.55,z],axis=-1),[5,h*.34,d+4])
    core=np.maximum(core,-vent)
    wx=np.abs(x)-(w+88)
    wingp=np.stack([wx,y-(wh-80)/2,z-35],axis=-1)
    wing=box(wingp,[88,(wh+80)/2,d*.84])
    inner=box(wingp-np.array([0,-20,0]),[69,(wh+80)/2-8,d*.84-23])
    wing=np.maximum(wing,-inner)
    # Repeating structural piers, terminated at the actual facade ends.
    rz=(z+42)%84-42
    ribs=box(np.stack([np.abs(x)-(w+4),y-(h-80)/2,rz],axis=-1),[18,(h+80)/2,5])
    ribs=np.maximum(ribs,np.abs(z)-(d+7))
    # Four hollow vertical pressure bodies grow from the shared wings.
    dz=np.abs(z)-d*.64
    radial=np.hypot(wx,dz)
    th=h*(.72+.22*(wh/540))
    drums=np.maximum(np.abs(radial-dr)-11,np.abs(y-(th-80)/2)-(th+80)/2)
    ring=np.maximum(np.abs(np.hypot(x,z)-r)-31,np.abs(y-ry)-18)
    # Massive upper cross beams physically join the crown and core.
    beam=box(p-np.array([0,ry,0]),[w+88,14,11])
    piers=box(np.stack([np.abs(x)-142,y-(h-80)/2,rz],axis=-1),[9,(h+80)/2,9])
    piers=np.maximum(piers,np.abs(z)-(d-45))
    galleries=box(np.stack([np.abs(x)-(w-55),(y+42)%84-42,z],axis=-1),[35,5,d-28])
    galleries=np.maximum.reduce([galleries,55-y,y-(h-50)])
    bridge=box(p-np.array([0,wh*.56,35]),[w+88,8,15])
    result=np.minimum.reduce([core,wing,ribs,drums,ring,beam,piers,galleries,bridge])
    # Fixed, full-depth and full-width routes: never close on a stationary walker.
    passage=box(p-np.array([0,-35,0]),[4.5,55,760])
    cross=box(p-np.array([0,-35,35]),[620,55,5])
    return np.maximum(result,-np.minimum(passage,cross))
def distance(p,state): return float(distances(p,state))
def covered_overhead(p,state):
    x,y,z=map(float,p);w,d,h,a,r,ry,wh,dr=parameters(state)
    core=abs(x)<w and abs(z)<d and y<h
    wing=abs(abs(x)-(w+88))<88 and abs(z-35)<d*.84 and y<wh
    drum=abs(math.hypot(abs(x)-(w+88),abs(z)-d*.64)-dr)<11 and y<h*(.72+.22*wh/540)
    ring=abs(math.hypot(x,z)-r)<31 and y<ry+18
    beam=abs(x)<w+88 and abs(z)<11 and y<ry+14
    return float(core or wing or drum or ring or beam)
def shelter_amount(p,state):
    x,y,z=map(float,p);w,d,h,a,r,ry,wh,dr=parameters(state)
    interior=max(0.,min(1.,(w-abs(x))/12.,(d-abs(z))/18.))*float(y<h-28)
    wing=max(0.,min(1.,(88-abs(abs(x)-(w+88)))/12.,(d*.84-abs(z-35))/18.))*float(y<wh-24)
    return max(interior,wing)*.96
def clearance(pos,state,base):
    p=np.asarray(pos,dtype=float)-[ANCHOR_XZ[0],base,ANCHOR_XZ[1]]
    return float(np.min(distances(p+np.array([[0,-1.1,0],[0,-.35,0],[0,.25,0]]),state)))
def resolve_position(pos,state,base,radius=.38):
    p=np.array(pos,dtype=float,copy=True)
    for _ in range(18):
        d=clearance(p,state,base)
        if d>=radius-1e-7:return p
        e=.025
        dx=clearance(p+[e,0,0],state,base)-clearance(p-[e,0,0],state,base)
        dz=clearance(p+[0,0,e],state,base)-clearance(p-[0,0,e],state,base)
        n=math.hypot(dx,dz)
        if n<1e-9:break
        p[[0,2]]+=np.array([dx,dz])/n*min(4.,radius-d+.002)
    if clearance(p,state,base)>=radius-1e-7:return p
    # Used only for malformed test starts or a symmetric position within a wall.
    for rad in np.arange(.5,82.,.5):
        angles=np.arange(32)*math.tau/32
        candidates=np.asarray(pos)+np.column_stack([np.sin(angles)*rad,np.zeros(32),np.cos(angles)*rad])
        for q in candidates:
            if clearance(q,state,base)>=radius:return q
    raise RuntimeError('No nearby safe position in the complex')
class LandmarkTransition:
    def __init__(self,index=0):
        self.index=index;self.target=index;self.phase=1.;self.swaps=0
        self.profile=parameters(index).copy();self.origin=self.profile.copy()
        self.weights=np.eye(4)[index].copy();self.origin_weights=self.weights.copy()
    def select(self,index):
        if index!=self.target:
            self.origin=self.profile.copy();self.origin_weights=self.weights.copy();self.target=index;self.index=index;self.phase=0.
    @property
    def visibility(self):return 1.
    def update(self,dt,pos,base):
        old=self.phase;self.phase=min(1.,self.phase+max(0.,dt)/MORPH_SECONDS)
        f=self.phase*self.phase*(3.-2*self.phase)
        self.profile=self.origin*(1-f)+parameters(self.target)*f
        self.weights=self.origin_weights*(1-f)+np.eye(4)[self.target]*f
        if old<1 and self.phase==1:self.swaps+=1
        if old<1:return resolve_position(pos,self.profile,base)
        return pos
