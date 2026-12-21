"""Additive revision assets. Leaves the approved snow and crust recordings intact."""
from pathlib import Path
import json
import wave
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import butter, sosfilt
from PIL import Image

ROOT=Path(__file__).parent/'assets'
SR=44100
rng=np.random.default_rng(261027)

def blurred_noise(n,sigma):
    a=gaussian_filter(rng.normal(size=(n,n)),sigma,mode='wrap')
    return a/a.std()

def build():
    density=sum(weight*blurred_noise(1024,sigma) for weight,sigma in [(1.,65),(.48,29),(.21,12),(.09,4)])
    density=np.clip(density/6+.5,0,1)
    Image.fromarray(np.uint8(density*255)).save(ROOT/'clouds.png')
    metrics={}
    for k in range(18):
        duration=rng.uniform(.56,.78)
        t=np.arange(int(duration*SR))/SR
        def band(lo,hi):
            return sosfilt(butter(2,[lo,hi],btype='band',fs=SR,output='sos'),rng.normal(size=len(t)))
        compression=band(45,260);powder=band(180,1650);brush=band(600,2400)
        env=(1-np.exp(-t/.032))*np.exp(-t/rng.uniform(.12,.17))
        a=(compression*.92+powder*.46)*env
        a+=brush*.09*np.exp(-((t-.29)/.14)**2)
        a*=np.minimum(t/.02,1)*np.minimum((duration-t)/.07,1)
        a*=rng.uniform(.29,.38)/max(np.abs(a))
        stereo=np.column_stack([a,a])
        with wave.open(str(ROOT/f'soft{k:02}.wav'),'wb') as f:
            f.setparams((2,2,SR,len(t),'NONE','not compressed'))
            f.writeframes(np.int16(stereo*32767).tobytes())
        metrics[f'soft{k:02}']={'peak':float(np.max(np.abs(a))),'rms':float(np.sqrt(np.mean(a*a)))}
    (ROOT/'soft_metrics.json').write_text(json.dumps(metrics,indent=2))
    print('Built cloud density and 18 soft-powder footfalls; original assets preserved.')

if __name__=='__main__':build()
