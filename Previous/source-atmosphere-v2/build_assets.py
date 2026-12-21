"""Deterministic, original procedural snow textures and dry winter foley."""
from pathlib import Path
import json
import wave
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.signal import butter, sosfilt
from PIL import Image, ImageDraw

ROOT = Path(__file__).parent / 'assets'
ROOT.mkdir(exist_ok=True)
RNG = np.random.default_rng(260126)
SR = 44100

def field(n, sigma):
    a = gaussian_filter(RNG.normal(size=(n, n)), sigma, mode='wrap')
    return a / a.std()

def textures():
    n = 1024
    y, x = np.mgrid[:n, :n] / n * 32
    warp = field(n, 42)
    # Long, broken, wind-shaped lips, only centimetres high on a level plain.
    phase = x * (np.pi*2*24/32) + y * (np.pi*2*8/32) + warp * 5.6
    ridges = (0.5 + 0.5 * np.sin(phase)) ** 3
    amplitude = .06 + .94 / (1 + np.exp(-field(n, 48)*2.7))
    height = .070 * ridges * amplitude + .035 * field(n, 70)
    height += .009 * field(n, (15, 55)) + .003 * field(n, (4, 13)) + .0005 * field(n, 1.0)
    # Store physical derivatives and elevation in a floating-point texture.
    dz = (np.roll(height, -1, 0)-np.roll(height, 1, 0)) / (64/n)
    dx = (np.roll(height, -1, 1)-np.roll(height, 1, 1)) / (64/n)
    packed = np.stack([height, dx, dz, field(n, 4)], -1).astype('float16')
    np.save(ROOT / 'snow.npy', packed)
    noise = np.stack([field(512, 1.2), field(512, 3), field(512, 8), field(512, 22)], -1)
    noise = np.clip(noise / 6 + .5, 0, 1)
    Image.fromarray(np.uint8(noise * 255), 'RGBA').save(ROOT / 'noise.png')
    icon=Image.new('RGBA',(256,256),(58,82,108,255))
    draw=ImageDraw.Draw(icon)
    draw.ellipse((151,64,187,100),fill=(255,219,164,255))
    draw.polygon([(0,166),(95,143),(184,155),(256,138),(256,256),(0,256)],fill=(227,235,241,255))
    icon.save(ROOT/'snow.ico',sizes=[(16,16),(32,32),(48,48),(64,64),(128,128),(256,256)])
    icon.save(ROOT/'icon.png')

def band(a, low, high):
    return sosfilt(butter(2, [low, high], btype='bandpass', fs=SR, output='sos'), a)

def normalize(a, peak):
    return a * (peak / max(float(np.max(np.abs(a))), 1e-9))

METRICS = {}
def save(name, a):
    if a.ndim == 1:
        a = np.column_stack([a, a])
    assert np.isfinite(a).all() and np.max(np.abs(a)) < 1
    pcm = np.int16(a * 32767)
    with wave.open(str(ROOT / (name + '.wav')), 'wb') as f:
        f.setnchannels(2); f.setsampwidth(2); f.setframerate(SR)
        f.writeframes(pcm.tobytes())
    METRICS[name] = {'seconds':len(a)/SR, 'peak':float(np.max(np.abs(a))),
                     'rms':float(np.sqrt(np.mean(a*a))),
                     'loop_seam':float(np.max(np.abs(a[0]-a[-1])))}

def steps():
    for k in range(24):
        duration = RNG.uniform(.53, .72)
        t = np.arange(int(SR * duration))/SR
        n = len(t)
        # Weight compresses the powder, cracks small grains, then scuffs free.
        weight = (1-np.exp(-t/0.012))*np.exp(-t/RNG.uniform(.08,.12))
        crunch = band(RNG.normal(size=n), 350, 4800)
        granular = np.zeros(n)
        for _ in range(80):
            start = int(RNG.beta(1.4, 4)*min(n-1000,SR*.38))
            size = int(RNG.integers(35,400))
            pulse = RNG.normal(size=size) * np.exp(-np.arange(size)/(size*.18))
            granular[start:start+size] += pulse * RNG.uniform(.1,.65)
        granular = band(granular, 650, 7000)
        compress = band(RNG.normal(size=n), 55, 280)
        drag = band(RNG.normal(size=n), 550, 3300)
        release = np.exp(-((t-.30)/.10)**2)*.11
        a = .85*compress*weight + .27*crunch*weight + .30*granular + drag*release
        a *= np.minimum(t/.008, 1) * np.minimum((duration-t)/.06, 1)
        save(f'step{k:02}', normalize(a, RNG.uniform(.40,.53)))
    t = np.arange(int(SR*2.9))/SR
    a = band(RNG.normal(size=len(t)), 180, 1700)
    env = np.sin(np.pi*np.clip(t/2.9,0,1))**2
    a *= env * (.7+.3*np.sin(t*2))
    save('breath', normalize(a,.13))

def winds():
    for name, duration, lo, hi in [('air',23,60,850),('powder',31,650,4500),('hood',37,35,360)]:
        n = duration*SR
        frequency = np.fft.rfftfreq(n,1/SR)
        # Circular spectral synthesis gives a continuous, click-free loop.
        envelope = (frequency/(lo+frequency))**2 / (1+(frequency/hi)**3)
        envelope /= np.sqrt(np.maximum(frequency,20))
        envelope[0]=0
        stereo=[]
        for side in range(2):
            spec=(RNG.normal(size=len(frequency))+1j*RNG.normal(size=len(frequency)))*envelope
            a=np.fft.irfft(spec,n)
            stereo.append(normalize(a,.34))
        save(name,np.stack(stereo,axis=1))

if __name__ == '__main__':
    textures(); steps(); winds()
    (ROOT/'audio_metrics.json').write_text(json.dumps(METRICS,indent=2))
    print('Built original snow material, 24 footsteps, breath and 3 seamless wind beds.')
