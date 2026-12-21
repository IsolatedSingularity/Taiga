"""Original compacted-snow pressure/release variants. Preserves earlier banks."""
import wave
from pathlib import Path
import numpy as np
from scipy.signal import butter,sosfilt

ROOT=Path(__file__).parent/'assets'
SR=44100
rng=np.random.default_rng(51922)
for k in range(16):
    duration=rng.uniform(.55,.76)
    t=np.arange(int(SR*duration))/SR
    def band(low,high):
        return sosfilt(butter(2,[low,high],btype='band',fs=SR,output='sos'),rng.normal(size=len(t)))
    heel=(1-np.exp(-t/.018))*np.exp(-t/.075)
    toe=np.exp(-((t-rng.uniform(.11,.20))/.065)**2)
    pressure=band(65,650)*(.65*heel+.38*toe)
    grains=band(700,2900)*(heel*.14+toe*.10)
    release=band(280,1250)*np.exp(-((t-.34)/.10)**2)*.07
    a=(pressure+grains+release)*np.minimum(t/.01,1)*np.minimum((duration-t)/.065,1)
    a*=rng.uniform(.36,.43)/np.max(np.abs(a))
    with wave.open(str(ROOT/f'dense{k:02}.wav'),'wb') as f:
        f.setparams((2,2,SR,len(t),'NONE','not compressed'))
        f.writeframes(np.int16(np.column_stack([a,a])*32767).tobytes())
print('16 distinct heel-to-toe compacted-snow variants')
