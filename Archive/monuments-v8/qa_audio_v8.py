"""Actual SDL postmix, dynamic reflection tails and conservative gain checks."""
import os
os.environ['SDL_AUDIODRIVER']='dummy'
import ctypes,json,time,math,wave
from pathlib import Path
import numpy as np
import pygame
from snow import Audio,ROOT
from soundscape import Soundscape,OUTPUT_GAIN,ECHO_GAIN,ECHO_VOICES
from acoustics import AcousticProbe
OUT=ROOT/'validation/v8'
pygame.mixer.pre_init(44100,-16,2,512);pygame.init();voice=Audio();space=Soundscape(ROOT)
blocks=[];callback_type=ctypes.CFUNCTYPE(None,ctypes.c_void_p,ctypes.POINTER(ctypes.c_ubyte),ctypes.c_int)
@callback_type
def capture(_,stream,length):blocks.append(np.frombuffer(ctypes.string_at(stream,length),dtype='<i2').reshape(-1,2).copy())
dll=ctypes.CDLL(str(Path(pygame.__file__).parent/'SDL2_mixer.dll'));dll.Mix_SetPostMix.argtypes=[callback_type,ctypes.c_void_p];dll.Mix_SetPostMix(capture,None)
def peak():
 pygame.time.wait(40);blocks.clear();pygame.time.wait(100);assert blocks
 return np.max(abs(np.concatenate(blocks).astype('int32')),axis=0)
def zero():assert max(peak())==0
report={}
try:
 pygame.mixer.stop();tone=pygame.sndarray.make_sound(np.full((44100*4,2),10000,dtype='int16'))
 voice.master=1.;voice.wind_gain=1.;voice.music_gain=0.;voice.previous_breath=0
 voice.steps=[tone]*24;voice.soft_steps=[tone]*18;voice.dense_steps=[tone]*16;voice.wet_steps=[tone]*8
 for _ in range(8):voice.step(2.35,.7)
 full=peak();assert min(full)>1000
 voice.master=.25;voice.update(7,.5,0,0,True,.1);quarter=peak();assert np.all(abs(quarter/full-.25)<.04),(full,quarter)
 voice.muted=True;voice.update(7.1,.5,0,0,True,.1);zero()
 voice.muted=False;voice.update(7.2,.5,0,0,False,.1);zero();pygame.mixer.stop()
 report['foley_full_peak']=full.tolist();report['foley_quarter_peak']=quarter.tolist()
 space.probe_age=-999;space.wait=999;space.probe.paths=[(.18,.8,-.6,.7),(.4,.7,.7,.5),(1.7,.5,0,.3)]
 space.update(.1,np.array([-58,1.68,28]),0,0,1,.5,1,True,1)
 dry=np.zeros((22050,2));dry[:4410]=np.column_stack([np.sin(np.arange(4410)*.1),np.sin(np.arange(4410)*.1)])*.3
 for _ in range(ECHO_VOICES):
  space.step(dry)
  active=[c for c in space.echo_channels if c.get_busy()];active[-1].pause()
 assert space.echoes==ECHO_VOICES
 sounds=[c.get_sound() for c in space.echo_channels];space.step(dry)
 assert space.skipped_echoes==1 and sounds==[c.get_sound() for c in space.echo_channels]
 for c in space.echo_channels:c.unpause()
 space.update(.1,np.array([-58,1.68,28]),0,0,1,.5,0,True,1);zero()
 space.update(.1,np.array([-58,1.68,28]),0,0,1,.5,1,False,1);zero()
 space.update(.1,np.array([-58,1.68,28]),0,0,1,.5,1,True,1)
 maximum=max(s.get_length() for s in sounds);mixed=0;start=time.monotonic();blocks.clear()
 while mixed<(maximum*44100+1024) and time.monotonic()-start<12:
  pygame.time.wait(25);mixed=sum(len(b) for b in blocks)
 assert mixed>=maximum*44100+1024 and not any(c.get_busy() for c in space.echo_channels)
 # Verify the runtime's nonblocking path too, including reservation and playback.
 space.queue_step(dry);assert len(space.pending_returns)==1
 deadline=time.monotonic()+3
 while space.pending_returns and time.monotonic()<deadline:
  pygame.time.wait(10);space.update(.01,np.array([-58,1.68,28]),0,0,1,.5,1,True,1)
 assert not space.pending_returns and not space.reserved
 assert space.echoes==ECHO_VOICES+1
 report['asynchronous_reflection_playback']=True
 report['reflection_tails']={'voices':ECHO_VOICES,'busy_tails_preserved':True,'duration_seconds':maximum,'actual_mixed_frames':mixed,'finished_naturally':True}
 pygame.mixer.stop();voice=Audio();space.close();space=Soundscape(ROOT);voice.master=1.;voice.wind_gain=1.;voice.music_gain=1.
 space.probe_age=-999;space.wait=999
 measured=[]
 for rain in (0.,.5,1.):
  voice.rain=rain;space.rain=rain;voice.active=True
  voice.update(15,.9,0,2.8,True,.1);space.update(.1,np.array([-58,1.68,28]),0,1 if rain else 0,1,.9,1,True,1,.5)
  for _ in range(6):voice.step(2.8,.7)
  space.respond(space.last_state);a=peak();assert max(a)<.95*32768
  measured.append(a.tolist())
 voice.muted=True;voice.update(16,.9,0,0,True,.1);space.update(.1,np.array([-58,1.68,28]),0,1,1,.9,0,True,1,1);zero()
 report['actual_mix_peaks_by_rain']=measured;report['mute_and_focus_silence']=True
 def asset_peak(pattern):
  return max(float(np.max(abs(pygame.sndarray.array(pygame.mixer.Sound(str(p))).astype(float))))/32768 for p in (ROOT/'assets').glob(pattern))
 crust,soft,dense=(asset_peak(p) for p in ('step*.wav','soft*.wav','dense*.wav'))
 softness=np.linspace(.08,.95,1000);weights=np.array([(1-softness)**1.7,softness**1.2,1.8*softness*(1-softness)]);weights/=weights.sum(axis=0)
 dry_foot=float(np.max(weights.T@np.array([crust,soft*1.4,dense*1.15])))*(.95*(.46+2.8*.065))*2
 foot=max(dry_foot,(dry_foot*.28+asset_peak('wetstep*.wav')*.46*2))
 wind=asset_peak('air.wav')*.22*1.32+asset_peak('powder.wav')*.16*1.32+asset_peak('hood.wav')*.065*1.12
 # Breath originally tracked the wall-resolved speed; cap it at the foley's 2.8 m/s calibration.
 breath=asset_peak('breath.wav')*(.08+2.8*.025);music=asset_peak('piano.ogg')*.19
 bed=asset_peak('resonance*.wav')*.54*math.sqrt(.875)
 architecture=max(bed,bed*.2+asset_peak('contact*.wav')*.16)+max(asset_peak('structure*.wav'),asset_peak('answer*.wav'))*.27*1.55+.24*ECHO_GAIN*ECHO_VOICES*1.45
 rain=asset_peak('rain.wav')*.17
 bound=foot+wind+breath+music+architecture+rain
 report['constructive_bound_raw']=bound;report['constructive_bound_calibrated']=bound*OUTPUT_GAIN;report['output_gain']=OUTPUT_GAIN
 report['components']={'foot':foot,'wind':wind,'breath':breath,'music':music,'architecture':architecture,'rain':rain}
 report['subjective_headphone_listening']=False
 (OUT/'audio.json').write_text(json.dumps(report,indent=2));assert bound*OUTPUT_GAIN<.95,report
 print(json.dumps(report,indent=2))
finally:
 dll.Mix_SetPostMix(callback_type(),None);space.close();pygame.quit()
