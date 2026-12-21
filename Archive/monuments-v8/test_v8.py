"""Acceptance for the manually transformed, inhabitable v8 environment."""
import os
os.environ['SDL_AUDIODRIVER']='dummy'
from pathlib import Path
from types import SimpleNamespace
import math,wave,hashlib,json
import numpy as np
import pygame
import pytest
from landmarks import parameters,PROFILES,distances,distance,clearance,resolve_position,LandmarkTransition,ANCHOR_XZ,covered_overhead,shelter_amount
from world import SceneCycle,dune_height
from acoustics import AcousticProbe,reflected_pcm
from sky_control import FieldUI,GROUND,MUTED,SELECTED
from preferences import DEFAULTS,load,save,sanitize
from interaction import Listening,listening_surface,WalkAssist
ROOT=Path(__file__).parent
@pytest.mark.parametrize('time',[0,479,690,1440,100000])
def test_every_normal_launch_starts_low_sun_and_never_advances_itself(time):
 c=SceneCycle(time);c.update(3000);assert (c.index,c.time,c.storm,c.rain,c.manual)==(0,0,0,0,True)
@pytest.mark.parametrize('target',range(4))
def test_manual_weather_reaches_exact_endpoints_without_resetting_on_interrupt(target):
 c=SceneCycle(state=3);c.select(1);c.update(7);before=(c.time,c.storm,c.rain)
 c.select(target);assert (c.time,c.storm,c.rain)==before
 c.update(24);assert (c.time,c.storm,c.rain)==(c.times[target],float(target==3),float(target==1))
 c.update(1000);assert c.time==c.times[target]
@pytest.mark.parametrize('a',range(4))
@pytest.mark.parametrize('b',range(4))
def test_live_geometry_is_continuous_and_permanent_routes_survive_every_transition(a,b):
 tr=LandmarkTransition(a);tr.select(b);p=np.array([ANCHOR_XZ[0],1.68,ANCHOR_XZ[1]])
 old=tr.profile.copy()
 for _ in range(24):
  p=tr.update(1,p,0);assert tr.visibility==1 and np.max(abs(tr.profile-old))<35
  profile=tr.profile;old=profile.copy()
  np.testing.assert_allclose(tr.weights@PROFILES,profile,atol=1e-10);assert abs(tr.weights.sum()-1)<1e-12
  for z in (-600,-360,-280,0,35,280,360,600):assert distance((0,1.68,z),profile)>1
  for x in (-520,-340,-210,0,210,340,520):assert distance((x,1.68,35),profile)>1
 np.testing.assert_allclose(tr.profile,PROFILES[b],atol=1e-12)
def test_retargeting_a_morph_preserves_its_geometry():
 tr=LandmarkTransition();p=np.array([-58,1.68,-530]);tr.select(3);tr.update(6,p,0);before=tr.profile.copy()
 tr.select(1);np.testing.assert_array_equal(before,tr.profile);tr.update(0,p,0);np.testing.assert_array_equal(before,tr.profile)
@pytest.mark.parametrize('state',range(4))
def test_scale_and_clearance_use_the_new_architecture(state):
 w,d,h,*_=PROFILES[state]
 assert 2*(w+176)>8*[92,53,68,46][state]
 assert 2*d>8*[38,46,68,46][state]
 assert h>8*[42,58,55,84][state]
 for local in ([w-5,1.68,-d+12],[w+88+PROFILES[state,7],1.68,-d*.64]):
  p=np.asarray(local)+[ANCHOR_XZ[0],0,ANCHOR_XZ[1]];q=resolve_position(p,state,0)
  assert clearance(q,state,0)>=.38-1e-6 and np.linalg.norm(q-p)<40
 assert covered_overhead((0,1.68,0),state)==1 and shelter_amount((0,1.68,0),state)>.9
 assert covered_overhead((600,1.68,600),state)==0 and shelter_amount((600,1.68,600),state)==0
@pytest.mark.parametrize('state',range(4))
def test_listening_uses_the_actual_wall_and_cannot_reach_through_a_door(state):
 w,d,*_=PROFILES[state];ground=lambda x,z:-10.
 pos=np.array([ANCHOR_XZ[0]+12,1.68,ANCHOR_XZ[1]-d-1])
 assert listening_surface(pos,[0,0,1],state,0,1,ground) is not None
 assert listening_surface(pos,[0,0,-1],state,0,1,ground) is None
 pos[0]=ANCHOR_XZ[0]
 assert listening_surface(pos,[0,0,1],state,0,1,ground) is None
@pytest.mark.parametrize('size',[(640,480),(800,600),(1280,800),(1920,1200)])
def test_weather_only_selector_has_four_reachable_pointer_and_keyboard_targets(size):
 pygame.font.init();pygame.display.init();ui=FieldUI(ROOT);c=SceneCycle();audio=SimpleNamespace(muted=False)
 ui.open=True;ui.layout(size,c,DEFAULTS,audio)
 assert len(ui.items)==4 and all(i.kind=='weather' for i in ui.items)
 assert pygame.Rect((0,0),size).contains(ui.panel)
 for i,item in enumerate(ui.items):
  point=(ui.panel.x+item.rect.centerx,ui.panel.y+item.rect.centery)
  assert ui.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN,button=1,pos=point),size,c,DEFAULTS,audio)==('state',i)
 ui.focus=3;ui.handle(pygame.event.Event(pygame.KEYDOWN,key=pygame.K_TAB,mod=0),size,c,DEFAULTS,audio);assert ui.focus==0
 surface,rect=ui.draw(size,c,DEFAULTS,audio);assert surface.get_size()==rect.size
 assert ui.handle(pygame.event.Event(pygame.KEYDOWN,key=pygame.K_RETURN),size,c,DEFAULTS,audio)==('state',0)
def test_native_contrast_and_preferences_still_meet_their_existing_contract(tmp_path):
 def lum(color):
  x=np.array(color)/255.;x=np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4);return x@np.array([.2126,.7152,.0722])
 for bg in (GROUND,SELECTED):assert (lum(MUTED)+.05)/(lum(bg)+.05)>=4.5
 file=tmp_path/'Settings.json';file.write_text('{bad');assert load(file)==DEFAULTS
 p=sanitize({'master':float('nan'),'pixels':99,'sway':'false','exposure':9});assert p['master']==DEFAULTS['master'] and p['pixels']==2 and p['sway'] is True
 assert save(file,p) and load(file)==p
def test_geometric_probe_distinguishes_rooms_from_snowfield():
 ground=lambda x,z:np.zeros_like(x)-2
 inside=AcousticProbe().sample(np.array([-58,1.68,28]),PROFILES[0],0,ground,0)
 outside=AcousticProbe().sample(np.array([-58,1.68,-1100]),PROFILES[0],0,ground,0)
 assert inside.enclosure>outside.enclosure and len(inside.paths)>0
 assert all(.017<=p[0]<=4.5 and 0<=p[1]<=.8 for p in inside.paths)
def test_reflections_follow_travel_time_pan_and_are_bounded():
 dry=np.zeros((1024,2));dry[8]=.5
 pcm=reflected_pcm(dry,[(.12,.8,1,.7)])
 assert not pcm[:round(.12*44100)].any()
 assert np.max(abs(pcm[:,1].astype(float)))>np.max(abs(pcm[:,0].astype(float)))*2
 assert np.max(abs(pcm.astype(float)))<=.241*32768
@pytest.mark.parametrize('name',['resonance0','resonance1','resonance2','resonance3','rain'])
def test_new_original_loops_are_deep_seamless_and_gain_staged(name):
 with wave.open(str(ROOT/'assets'/f'{name}.wav'),'rb') as f:
  assert (f.getframerate(),f.getnchannels())==(44100,2);a=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').reshape(-1,2).astype(float)/32768
 assert max(abs(a).ravel())<.241 and abs(a.mean())<.0001
 assert max(abs(a[-1]-a[0]))<np.percentile(abs(np.diff(a,axis=0)),99.9)
 if name.startswith('resonance'):
  power=abs(np.fft.rfft(a[:,0]))**2;freq=np.fft.rfftfreq(len(a),1/44100)
  assert power[freq<90].sum()/power.sum()>.50
  assert power[(freq>90)&(freq<900)].sum()/power.sum()>.005
@pytest.mark.parametrize('entry',json.loads((ROOT/'assets'/'concrete-provenance.json').read_text(encoding='utf-8-sig')))
def test_photographic_material_maps_match_the_published_source(entry):
 assert hashlib.md5((ROOT/'assets'/entry['file']).read_bytes()).hexdigest()==entry['md5']

@pytest.mark.parametrize('local',[(242.4,1.68,-110),(16,1.68,350.4)])
def test_stationary_walker_is_displaced_smoothly_by_a_shrinking_wall(local):
 tr=LandmarkTransition(3);tr.select(0);p=np.asarray(local)+[ANCHOR_XZ[0],0,ANCHOR_XZ[1]]
 for _ in range(480):
  before=p.copy();p=tr.update(.05,p,0)
  assert clearance(p,tr.profile,0)>=.38-1e-6
  assert np.linalg.norm(p-before)<.6
