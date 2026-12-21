"""Prepare a licensed piano recording for distant, quiet playback. No synthesis."""
from pathlib import Path
import subprocess
import json
import hashlib
import numpy as np
from scipy.signal import butter,sosfilt

ROOT=Path(__file__).parent
SOURCE=ROOT/'music'/'Prelude-No-23.m4a'
SR=44100
raw=subprocess.run(['ffmpeg','-v','error','-i',str(SOURCE),'-ar',str(SR),'-ac','2','-f','f32le','pipe:1'],check=True,capture_output=True).stdout
a=np.frombuffer(raw,dtype='f4').reshape(-1,2).copy()
a=sosfilt(butter(2,70,btype='highpass',fs=SR,output='sos'),a,axis=0)
a=sosfilt(butter(2,2100,btype='lowpass',fs=SR,output='sos'),a,axis=0)
# Early reflections become a subdued, diffuse tail rather than a foreground piano.
wet=np.zeros_like(a)
for delay,gain in [(.083,.10),(.139,.08),(.227,.065),(.371,.045),(.613,.025)]:
    n=int(delay*SR)
    wet[n:]+=a[:-n,::-1]*gain
a+=wet
a*=.48/np.max(np.abs(a))
t=np.arange(len(a))/SR
fade=np.minimum(t/5.,1)*np.minimum((t[-1]-t)/7.,1)
a*=fade[:,None]
subprocess.run(['ffmpeg','-v','error','-y','-f','f32le','-ar',str(SR),'-ac','2','-i','pipe:0','-c:a','libvorbis','-q:a','5',str(ROOT/'assets'/'piano.ogg')],input=a.astype('f4').tobytes(),check=True)
(ROOT/'music'/'provenance.json').write_text(json.dumps({'title':'Prelude No. 23','artist':'Chris Zabriskie','album':'Preludes','license':'CC BY 4.0','source':'https://audio.chriszabriskie.com/preludes/preludes-23.m4a','permission':'https://chriszabriskie.com/use/','source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'seconds':len(a)/SR,'processed_peak':float(np.max(np.abs(a))),'processed_rms':float(np.sqrt(np.mean(a*a))),'changes':'High/low pass filtering, subtle reflected tail, gain adjustment, beginning/end fades, Ogg transcoding.'},indent=2))
print('Prepared licensed distant piano:',round(len(a)/SR,2),'seconds')
