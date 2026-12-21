"""Spatial structure beds and bounded, uninterrupted reflection voices."""
import math,random,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pygame
from acoustics import AcousticProbe, reflected_pcm
from landmarks import parameters
from world import dune_height
from landmarks import ANCHOR_XZ
from audio_mix import play_at

OUTPUT_GAIN=.68
ECHO_VOICES=16
CONTACT_CHANNEL=21
CHANNEL_COUNT=44
ECHO_GAIN=.025  # Per voice: headroom covers all four tails sounding together.

class Soundscape:
    def __init__(self,root):
        self.enabled=pygame.mixer.get_init() is not None
        self.levels=[(0.,0.)]*4;self.age=0.;self.wait=31.;self.events=0;self.echoes=0;self.skipped_echoes=0
        self.return_worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix="acoustic-return");self.pending_returns=[];self.reserved=set()
        self.worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix="acoustic-probe");self.future=None;self.occlusion_mix=0.
        self.mix_weights=None;self.profile=None;self.probe=AcousticProbe();self.probe_age=1.;self.base=0.;self.rain=0.;self.rain_level=0.;self.reflection_sounds=[]
        self.last_state=None;self.near=0.;self.pan=0.;self.reverb=0.;self.mute=True;self.master=0.;self.rng=random.Random(519502)
        self.event_level=(0.,0.);self.echo_level=(0.,0.);self.visibility=0.;self.responses=0
        if not self.enabled:return
        pygame.mixer.set_num_channels(max(CHANNEL_COUNT,pygame.mixer.get_num_channels()))
        self.beds=[pygame.mixer.Sound(str(root/'assets'/f'resonance{i}.wav')) for i in range(4)]
        self.filtered_beds=[];self.filtered_channels=[]
        for i,sound in enumerate(self.beds):
            pcm=pygame.sndarray.array(sound).astype(float)/32768.
            f=np.fft.rfftfreq(len(pcm),1/44100.);spectrum=np.fft.rfft(pcm,axis=0)
            filtered=np.fft.irfft(spectrum/(1+(f[:,None]/320.)**4),n=len(pcm),axis=0)
            filtered*=min(1.,.24/max(np.max(abs(filtered)),1e-9))
            s=pygame.sndarray.make_sound(np.ascontiguousarray(np.round(filtered*32767).astype('int16')))
            c=pygame.mixer.Channel(40+i);play_at(c,s,0.,loops=-1)
            self.filtered_beds.append(s);self.filtered_channels.append(c)
        self.strains=[pygame.mixer.Sound(str(root/'assets'/f'structure{i}.wav')) for i in range(4)]
        self.returns=[]
        self.rain_sound=pygame.mixer.Sound(str(root/'assets'/'rain.wav'));self.rain_channel=pygame.mixer.Channel(11)
        play_at(self.rain_channel,self.rain_sound,0.,loops=-1)
        self.contacts=[pygame.mixer.Sound(str(root/'assets'/f'contact{i}.wav')) for i in range(4)]
        self.answers=[pygame.mixer.Sound(str(root/'assets'/f'answer{i}.wav')) for i in range(4)]
        self.contact=pygame.mixer.Channel(CONTACT_CHANNEL);self.contact.set_volume(0.)
        self.channels=[pygame.mixer.Channel(12+i) for i in range(4)]
        for c,s in zip(self.channels,self.beds):play_at(c,s,0.,loops=-1)
        self.event=pygame.mixer.Channel(16)
        self.echo_channels=[pygame.mixer.Channel(24+i) for i in range(ECHO_VOICES)]

    def update(self,dt,pos,yaw,state,visibility,gust,master,active,enclosure=1.,listening=0.):
        profile=parameters(state) if self.profile is None else self.profile
        w,d,h,*_=profile
        dx=ANCHOR_XZ[0]+w-pos[0];dz=ANCHOR_XZ[1]+d*.3-pos[2]
        distance=math.hypot(dx,dz);self.near=math.exp(-distance/640.)
        self.pan=math.sin(math.atan2(dx,dz)-yaw)
        self.probe_age+=dt
        if self.future is not None and self.future.done():
            self.probe=self.future.result();self.future=None
        if self.probe_age>=.38 and self.future is None:
            self.future=self.worker.submit(AcousticProbe().sample,np.array(pos,copy=True),np.array(profile,copy=True),self.base,dune_height,yaw)
            self.probe_age=0.
        self.occlusion_mix+=(float(self.probe.occluded)-self.occlusion_mix)*(1-math.exp(-max(dt,0.)*5.))
        self.reverb=min(1.,sum(p[1] for p in self.probe.paths)/5.)*(.3+.7*enclosure)
        self.master=master*OUTPUT_GAIN if active else 0.;self.mute=self.master<=0;self.visibility=visibility
        if not self.enabled:return
        if state!=self.last_state:
            if self.last_state is not None:self.wait=self.age
            self.contact.stop();self.last_state=state
        self.rain_level=self.master*.17*self.rain*(1.-enclosure*.82)
        self.rain_channel.set_volume(self.rain_level,self.rain_level)
        self.age+=dt if active else 0.
        for i,c in enumerate(self.channels):
            weight=float(i==state) if self.mix_weights is None else float(self.mix_weights[i])
            target=(.14+.40*self.near)*visibility*(.7+gust*.3)*self.master*weight
            target*=1.-listening*.8
            filtered_target=target*self.occlusion_mix*.68
            target*=1.-self.occlusion_mix
            l=target*math.sqrt((1-self.pan*.75)*.5);r=target*math.sqrt((1+self.pan*.75)*.5)
            self.levels[i]=(l,r);c.set_volume(l,r)
            self.filtered_channels[i].set_volume(filtered_target*math.sqrt((1-self.pan*.75)*.5),filtered_target*math.sqrt((1+self.pan*.75)*.5))
        event_gain=self.master*(.09+.18*self.near)*visibility
        self.event_level=(event_gain*(1-self.pan*.55),event_gain*(1+self.pan*.55))
        echo_gain=self.master*ECHO_GAIN*self.reverb
        self.echo_level=(echo_gain*(1+self.pan*.45),echo_gain*(1-self.pan*.45))
        self.event.set_volume(*self.event_level)
        for c in self.echo_channels:c.set_volume(*self.echo_level)
        contact_level=self.master*.16*listening*visibility
        if contact_level>.0001:
            if not self.contact.get_busy():play_at(self.contact,self.contacts[state],0.,loops=-1)
            self.contact.set_volume(contact_level,contact_level)
        else:self.contact.set_volume(0.);self.contact.stop()
        # Only SDL object creation/playback stays on this thread. Numerical work is queued.
        remaining=[]
        for future,slot,requested in self.pending_returns:
            if not future.done():remaining.append((future,slot,requested));continue
            pcm=future.result();self.reserved.discard(slot)
            elapsed=time.perf_counter()-requested
            pcm=pcm[min(len(pcm),round(elapsed*44100)):].copy()
            if len(pcm)>128 and not self.mute:
                pcm[:128]=(pcm[:128].astype(float)*np.linspace(0,1,128)[:,None]).astype('int16')
                sound=pygame.sndarray.make_sound(pcm);channel=self.echo_channels[slot]
                self.reflection_sounds=[(c,s) for c,s in self.reflection_sounds if c.get_busy()]
                self.reflection_sounds.append((channel,sound));play_at(channel,sound,*self.echo_level);self.echoes+=1
        self.pending_returns=remaining
        if self.mute:return
        if self.age>=self.wait and visibility>.25 and not self.event.get_busy():
            play_at(self.event,self.strains[state],*self.event_level);self.events+=1
            self.wait=self.age+self.rng.uniform(27.,51.)

    def respond(self,state):
        if not self.enabled or self.mute or state!=self.last_state or self.visibility<.95:return False
        play_at(self.event,self.answers[state],*self.event_level)
        self.responses+=1;self.wait=self.age+self.rng.uniform(45.,70.)
        return True

    def step(self,dry=None):
        if not self.enabled or self.mute or self.reverb<=.08:return
        # Drop a new reflection if all voices are occupied. Existing tails finish
        # naturally instead of being restarted on every footfall.
        channel=next((c for c in self.echo_channels if not c.get_busy()),None)
        if channel is None:
            self.skipped_echoes+=1
            return
        if dry is None:return
        pcm=reflected_pcm(dry,self.probe.paths)
        sound=pygame.sndarray.make_sound(pcm)
        self.reflection_sounds=[(c,s) for c,s in self.reflection_sounds if c.get_busy()]
        self.reflection_sounds.append((channel,sound))
        play_at(channel,sound,*self.echo_level);self.echoes+=1

    def queue_step(self,dry):
        if not self.enabled or self.mute or self.reverb<=.08 or dry is None:return
        slot=next((i for i,c in enumerate(self.echo_channels) if i not in self.reserved and not c.get_busy()),None)
        if slot is None:self.skipped_echoes+=1;return
        requested=time.perf_counter();self.reserved.add(slot)
        future=self.return_worker.submit(reflected_pcm,np.array(dry,copy=True),list(self.probe.paths))
        self.pending_returns.append((future,slot,requested))

    def close(self):
        self.return_worker.shutdown(wait=True,cancel_futures=True)
        self.worker.shutdown(wait=True,cancel_futures=True)
