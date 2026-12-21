"""Original concrete-borne modes and restrained responses, reproducible offline."""
from pathlib import Path
import json,wave,hashlib
import numpy as np
from scipy.signal import butter,sosfilt
ROOT=Path(__file__).parent/'assets';SR=44100;rng=np.random.default_rng(707103)
def write(name,x,peak):
 x-=x.mean(axis=0);x*=peak/max(np.max(abs(x)),1e-9)
 pcm=np.round(x*32767).astype('<i2')
 with wave.open(str(ROOT/(name+'.wav')),'wb') as f:f.setparams((2,2,SR,0,'NONE','not compressed'));f.writeframes(pcm.tobytes())
 return {'seconds':len(x)/SR,'peak':float(np.max(abs(pcm.astype(float)))/32768),'rms':float(np.sqrt(np.mean(x*x))),'seam':float(np.max(abs(x[-1]-x[0]))),'sha256':hashlib.sha256((ROOT/(name+'.wav')).read_bytes()).hexdigest()}
report={}
for state,fund in enumerate((31.4,47.1,29.7,41.3)):
 seconds=6.;n=int(SR*seconds);t=np.arange(n)/SR
 modes=sum(np.sin(2*np.pi*round(fund*ratio*seconds)/seconds*t+phase)*gain for ratio,phase,gain in ((1,.3,.50),(1.51,1.1,.23),(2.07,.9,.12),(2.93,2.,.06),(4.11,.7,.02)))
 f=np.fft.rfftfreq(n,1/SR);spectrum=(rng.normal(size=len(f))+1j*rng.normal(size=len(f)))*np.exp(-(f/700)**2)*(1-np.exp(-(f/60)**2));noise=np.fft.irfft(spectrum,n);noise/=np.std(noise)
 pulse=.7+.12*np.sin(2*np.pi*t/3+.5)+.08*np.sin(2*np.pi*t/6)
 mono=modes*pulse+noise*.035
 loop=np.column_stack((mono,np.roll(mono,int(SR*.00065))*.94))
 report['contact'+str(state)]=write('contact'+str(state),loop,.16)
 # Unhurried, inharmonic returns. Short events have true zero endpoints.
 seconds=5.5;n=int(SR*seconds);t=np.arange(n)/SR;reply=np.zeros(n)
 for delay,ratio,gain,width in ((.48,1.,.65,.34),(2.05,1.017,.30,.59),(3.95,.497,.19,.73)):
  phase=np.maximum(0,t-delay);env=(1-np.exp(-phase*11))**3*np.exp(-phase/width)*(t>=delay)
  reply+=env*gain*(np.sin(2*np.pi*fund*ratio*phase)+.23*np.sin(2*np.pi*fund*2.93*phase))
 texture=sosfilt(butter(2,[110,850],fs=SR,btype='bandpass',output='sos'),rng.normal(size=n))
 reply+=texture*.025*np.sin(np.pi*t/seconds)**4
 stereo=np.column_stack((reply,np.roll(reply,int(SR*(.018+state*.004)))*.82))
 stereo[:1024]*=np.linspace(0,1,1024)[:,None];stereo[-4096:]*=np.linspace(1,0,4096)[:,None]
 # Remove DC before reapplying end windows, avoiding a constant-offset splice.
 stereo-=stereo.mean(axis=0);stereo[:1024]*=np.linspace(0,1,1024)[:,None];stereo[-4096:]*=np.linspace(1,0,4096)[:,None]
 report['answer'+str(state)]=write('answer'+str(state),stereo,.24)
(ROOT/'contact-provenance.json').write_text(json.dumps({'generator':'build_contact.py','seed':707103,'sample_rate':SR,'method':'original periodic modal synthesis, filtered noise and nonperiodic response envelopes; no external audio samples','assets':report},indent=2))
print(json.dumps(report,indent=2))
