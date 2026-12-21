"""Gameplay, acoustic attention and lightweight winter-air regression tests."""
import math,wave
from pathlib import Path
import numpy as np
import pytest
from interaction import WalkAssist,Listening,listening_surface
from winter_air import WinterAir
from landmarks import ANCHOR_XZ


def test_walk_assist_cancels_on_manual_input_focus_and_obstruction():
 w=WalkAssist();w.toggle();w.check(.1,1.32);assert w.active
 w.check(.1,1.32,manual=True);assert not w.active
 w.toggle();w.check(.1,1.32,allowed=False);assert not w.active
 w.toggle()
 for _ in range(5):w.check(.1,0.)
 assert not w.active

@pytest.mark.parametrize('state,local,forward',[(0,(12,1,-301),(0,0,1)),(1,(12,1,-351),(0,0,1)),(2,(12,1,-331),(0,0,1)),(3,(12,1,-381),(0,0,1))])
def test_listening_requires_visible_reachable_concrete(state,local,forward):
 pos=np.array(local)+[ANCHOR_XZ[0],0,ANCHOR_XZ[1]];ground=lambda x,z:-1.
 hit=listening_surface(pos,forward,state,0,1,ground)
 assert hit is not None and np.linalg.norm(hit-pos)<=2.6
 assert listening_surface(pos,forward,state,0,.5,ground) is None
 assert listening_surface(pos,-np.array(forward),state,0,1,ground) is None


def test_listening_does_not_trigger_through_doorways_or_buried_concrete():
 ground=lambda x,z:-1.
 assert listening_surface(np.array([ANCHOR_XZ[0],1,ANCHOR_XZ[1]-301]),[0,0,1],0,0,1,ground) is None
 assert listening_surface(np.array([ANCHOR_XZ[0]+12,1,ANCHOR_XZ[1]-301]),[0,0,1],0,0,1,lambda x,z:2.) is None


def attend(listener,state=0,seconds=3.2):
 for _ in range(round(seconds*60)):assert not listener.update(1/60,state,True,True)


def test_attention_is_player_led_and_requires_a_deliberate_hold():
 l=Listening()
 for _ in range(1000):assert not l.update(.05,0,True,False)
 attend(l,seconds=1.)
 for _ in range(200):assert not l.update(.05,0,True,False)
 assert l.answers==0
 attend(l)
 assert sum(l.update(.05,0,True,False) for _ in range(100))==1
 attend(l)
 assert sum(l.update(.05,0,True,False) for _ in range(100))==0


def test_cancelled_attention_can_be_retried_and_never_follows_scene_swap():
 l=Listening();attend(l);l.update(.1,0,True,False);assert l.pending is not None
 l.update(.1,0,True,False,active=False);assert l.pending is None and l.focus==0
 attend(l)
 assert sum(l.update(.05,0,True,False) for _ in range(100))==1
 attend(l,1);l.update(.1,1,True,False);l.update(.1,2,True,False)
 assert all(not l.update(.1,2,True,False) for _ in range(100))


def test_attention_easing_is_frame_rate_independent():
 levels=[]
 for rate in (30,60,144):
  l=Listening()
  for _ in range(rate):l.update(1/rate,0,True,True)
  levels.append(l.focus)
 assert max(levels)-min(levels)<1e-12


def test_winter_air_is_bounded_continuous_and_condition_specific():
 for t in np.linspace(0,5000,100):
  for gust in (0,.3,.6,1):
   for storm in (0,.5,1):
    air=WinterAir.sample(t,gust,storm,1440)
    assert all(0<=v<=1 for v in (air.crystals,air.fog,air.drift))
    nxt=WinterAir.sample(t+.016,gust,storm,1440)
    assert max(abs(getattr(nxt,k)-getattr(air,k)) for k in ('crystals','fog','drift'))<.003
 assert WinterAir.sample(40,0,0,0).fog==0
 assert WinterAir.sample(40,0,0,1440).fog>0
 assert WinterAir.sample(40,1,1,1440).crystals==0
 assert WinterAir.sample(40,1,1,1440).drift>0


def test_original_contact_assets_have_bounded_peaks_and_clean_loops():
 assets=Path(__file__).parent/'assets'
 for stem in ('contact','answer'):
  for state in range(4):
   with wave.open(str(assets/f'{stem}{state}.wav'),'rb') as f:
    assert f.getframerate()==44100 and f.getnchannels()==2
    a=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(float).reshape(-1,2)/32768
   assert max(abs(a).ravel())<(.161 if stem=='contact' else .241)
   assert max(abs(a[-1]-a[0]))<.002
   assert abs(a.mean())<.0001


def test_autowalk_stops_at_wall_while_manual_collision_can_slide():
 from landmarks import resolve_position
 w=WalkAssist();w.toggle();p=np.array([ANCHOR_XZ[0]+12.,1.,ANCHOR_XZ[1]-301.])
 collided=False
 for _ in range(180):
  before=p.copy();attempted=p+np.array([0.,0.,1.32/60]);p=resolve_position(attempted,0,0.)
  blocked=np.linalg.norm((p-attempted)[[0,2]])>.001
  w.check(1/60,np.linalg.norm((p-before)[[0,2]])*60,blocked=blocked)
  if blocked:
   collided=True
   assert not w.active
   slide=resolve_position(p+[.5,0,0],0,0.)
   assert slide[0]-p[0]>.49, 'Walking laterally along the wall remains possible.'
   break
 assert collided
