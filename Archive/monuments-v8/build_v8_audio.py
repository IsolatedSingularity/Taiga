"""Original structural and rain sound design, fixed seed, no paid service."""
from pathlib import Path
import json,hashlib,wave
import numpy as np
from scipy.signal import butter,sosfilt
ROOT=Path(__file__).parent/'assets';SR=44100;rng=np.random.default_rng(819510)
report={}
def write(name,x,peak):
    x=np.asarray(x,dtype=float)
    if x.ndim==1:x=np.column_stack([x,np.roll(x,19)])
    x-=x.mean(axis=0);x*=peak/max(np.max(abs(x)),1e-9)
    pcm=np.round(x*32767).astype('<i2');path=ROOT/(name+'.wav')
    with wave.open(str(path),'wb') as f:f.setparams((2,2,SR,0,'NONE','not compressed'));f.writeframes(pcm.tobytes())
    report[name]={'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'seconds':len(x)/SR,'peak':float(np.max(abs(x))),'rms':float(np.sqrt(np.mean(x*x))),'loop_delta':float(np.max(abs(x[0]-x[-1])))}
def band(n,lo,hi):
    # FFT filtering gives a periodic signal rather than a filter-start transient.
    f=np.fft.rfftfreq(n,1/SR);s=np.fft.rfft(rng.normal(size=n))
    mask=np.clip((f-lo)/(lo*.3+1),0,1)*np.clip((hi-f)/(hi*.3+1),0,1)
    x=np.fft.irfft(s*mask,n);return x/(np.std(x)+1e-9)
for state,fund in enumerate((27.,23.,31.,21.5)):
    seconds=32.;n=int(SR*seconds);t=np.arange(n)/SR
    # Nonharmonic structural modes and a slowly changing, audible throat.
    phase=lambda f:2*np.pi*round(f*seconds)/seconds*t
    sub=sum(g*np.sin(phase(fund*r)+p) for r,g,p in ((1,.46,0),(2.01,.24,.7),(3.07,.11,2),(1.483,.14,1.1)))
    stress=band(n,55,750)*(0.12+0.07*np.sin(phase(.09375)+state)**2)
    throat=sum(.045*np.sin(phase(f)+2.4*np.sin(phase(.0625+state*.03125))) for f in (94+state*7,137+state*11,211-state*13))
    slow=.67+.18*np.sin(phase(.03125)+state)+.12*np.sin(phase(.09375)+1)
    body=np.tanh((sub+stress+throat)*slow*1.35)
    width=band(n,110,1800)*.028
    write('resonance'+str(state),np.column_stack([body+width,body-width]),.24)
    seconds=11.+state;n=int(SR*seconds);t=np.arange(n)/SR
    env=(1-np.exp(-t/.9))*np.exp(-t/(3.2+state*.4))*np.minimum(1,(seconds-t)/1.5)**2
    excitation=band(n,75,1800);voice=np.zeros(n)
    for j,mode in enumerate((34+state*2,53,81+state*9,119,187+state*13,311,491)):
        wobble=np.sin(2*np.pi*(.15+j*.027)*t+state)
        voice+=np.sin(2*np.pi*mode*t+(.6+j*.12)*wobble)*(.22/(1+j*.5))
    voice+=excitation*(.06+.035*np.sin(t*7.1)**2)
    x=np.tanh(voice*1.6)*env;x[:256]*=np.linspace(0,1,256);x[-2048:]*=np.linspace(1,0,2048)
    write('structure'+str(state),x,.26)
# Rain: wide patter over a heavier low-frequency surface wash, not reused wind.
seconds=24.;n=int(SR*seconds);t=np.arange(n)/SR
rain=band(n,450,12500)*.12+band(n,70,950)*.025
for _ in range(280):
    start=int(rng.integers(n));length=int(rng.uniform(.006,.04)*SR);a=np.arange(length)/SR
    grain=rng.normal(size=length)*np.exp(-a/rng.uniform(.002,.009))*.11
    rain[(start+np.arange(length))%n]+=grain
write('rain',np.column_stack([rain,np.roll(rain,7919)]),.24)
for k in range(8):
    seconds=.68;n=int(SR*seconds);t=np.arange(n)/SR
    press=(1-np.exp(-t/.018))*np.exp(-t/.13)
    squelch=np.sin(2*np.pi*(160*t-75*t*t)+np.sin(t*31)*.8)*press*.25
    slush=band(n,220,3600)*press*.2+band(n,1200,9000)*np.exp(-((t-.22)/.055)**2)*.07
    x=(squelch+slush)*np.minimum(1,(seconds-t)/.08);x[:64]*=np.linspace(0,1,64);x[-256:]*=np.linspace(1,0,256)
    write('wetstep'+str(k),x,.20)
(ROOT/'v8-audio-provenance.json').write_text(json.dumps({'seed':819510,'generator':'build_v8_audio.py','sample_rate':SR,'method':'original periodic noise, inharmonic structural modes, phase-modulated formants, soft saturation, and original rain/slush synthesis','assets':report},indent=2))
print('Generated',len(report),'original sound assets')
