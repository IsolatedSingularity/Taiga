"""Optional movement assistance and close attention to the actual structure surface."""
import math
import numpy as np
from landmarks import ANCHOR_XZ,distance

class WalkAssist:
    def __init__(self):self.active=False;self.stall=0.
    def cancel(self):self.active=False;self.stall=0.
    def toggle(self):self.active=not self.active;self.stall=0.
    def check(self,dt,speed,manual=False,allowed=True,blocked=False):
        if manual or not allowed or blocked:self.cancel()
        elif self.active:
            self.stall=self.stall+dt if speed<.08 else 0.
            if self.stall>.4:self.cancel()

def listening_surface(pos,forward,state,base,visibility,ground):
    """A short ray to exposed concrete, never a range trigger through a doorway."""
    if visibility<.95:return None
    origin=np.array([ANCHOR_XZ[0],base,ANCHOR_XZ[1]])
    local=np.asarray(pos)-origin
    if math.hypot(local[0],local[2])>900. or distance(local,state)>2.6:return None
    t=.06
    for _ in range(32):
        point=local+np.asarray(forward)*t;d=distance(point,state)
        if d<.018:
            hit=point+origin
            return hit if hit[1]>ground(float(hit[0]),float(hit[2]))+.18 else None
        t+=max(.012,d*.72)
        if t>2.6:return None
    return None

class Listening:
    """An interruptible, player-led encounter. No timer fires while menus are open."""
    def __init__(self):
        self.focus=0.;self.dwell=0.;self.pending=None;self.state=None;self.heard=set();self.answers=0
    def cancel(self):self.focus=0.;self.dwell=0.;self.pending=None
    def update(self,dt,state,eligible,held,active=True):
        if not active or state!=self.state:
            self.cancel();self.state=state
            if not active:return False
        engaged=bool(eligible and held)
        self.focus+=(float(engaged)-self.focus)*(1-math.exp(-max(0.,dt)*4.))
        answered=False
        if engaged:
            self.dwell+=dt
        else:
            if self.dwell>=2.8 and state not in self.heard:
                self.pending=2.6+state*.7
            self.dwell=0.
        if self.pending is not None and not engaged:
            self.pending-=dt
            if self.pending<=0:
                self.pending=None;self.heard.add(state);self.answers+=1;answered=True
        return answered
