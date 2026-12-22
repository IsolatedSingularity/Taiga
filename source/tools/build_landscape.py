"""Bake licensed sky data and a repeatable snow landscape. Offline tools only."""
from pathlib import Path
import json, hashlib
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT=Path(__file__).resolve().parent
REF=ROOT.parent/'research-v4'

def read_rgbe(path):
    with open(path,'rb') as f:
        while f.readline().strip(): pass
        _,hs,_,ws=f.readline().split();h,w=int(hs),int(ws)
        a=np.empty((h,w,4),np.uint8)
        for y in range(h):
            header=f.read(4)
            assert header[:2]==b'\x02\x02' and int.from_bytes(header[2:],'big')==w
            for c in range(4):
                x=0
                while x<w:
                    n=f.read(1)[0]
                    if n>128:
                        n-=128;a[y,x:x+n,c]=f.read(1)[0]
                    else:a[y,x:x+n,c]=np.frombuffer(f.read(n),np.uint8)
                    x+=n
        return a[:,:,:3].astype('f4')*np.exp2(a[:,:,3].astype('f4')-136.)[:,:,None]

def main():
    a=read_rgbe(REF/'cloud-bank.hdr')
    assert np.isfinite(a).all() and np.max(a)>1
    h,w=a.shape[:2]
    lum=a.mean(2); sy,sx=np.unravel_index(lum[:h//2].argmax(),(h//2,w))
    # The photograph carries cloud structure and scattering. Its single sun is
    # removed locally so the simulation can lower the disk through the horizon.
    yy,xx=np.mgrid[:h,:w];d=np.sqrt((xx-sx)**2+(yy-sy)**2)
    blur=gaussian_filter(a,(9,9,0),mode=('nearest','wrap','nearest'))
    blend=np.clip((d-5)/8,0,1)[:,:,None]
    a=a*blend+np.minimum(blur,3)* (1-blend)
    ratio=a[:,:,0]/np.maximum(a[:,:,2],1e-4)
    mask=np.clip((ratio-.40)/.46,0,1)
    mask=mask*mask*(3-2*mask)
    mask*=np.clip((d-24)/24,0,1)
    # Store a soft opacity matte from the photograph for moonlight and extinction.
    rgba=np.concatenate([np.minimum(a,12),mask[:,:,None]],2)
    np.save(ROOT/'assets'/'sky-photo.npy',rgba.astype('f2'))
    stars=np.fromfile(REF/'stars.raw',dtype='<f4').reshape(3,2048,4096)[[2,0,1]].transpose(1,2,0)
    assert np.isfinite(stars).all() and stars.max()>.5
    enc_stars=np.rint(np.clip(stars,0,1)**(1/2.2)*255).astype(np.uint8)
    Image.fromarray(enc_stars,mode='RGB').save(ROOT/'assets'/'textures'/'star-map.png',optimize=True)
    Image.fromarray(np.uint8(np.clip(a/(a+.8),0,1)**(1/2.2)*255)).resize((1200,600)).save(REF/'sky-view.png')
    Image.fromarray(np.uint8(mask*255)).resize((1200,600)).save(REF/'cloud-matte.png')
    rng=np.random.default_rng(519)
    fields=[]
    for sigma in [95,28,10,3]:
        n=gaussian_filter(rng.standard_normal((1024,1024)),sigma,mode='wrap')
        fields.append(n/n.std())
    # Large deposits and hollows, with localized smaller banks. No periodic sine ribs.
    broad,medium,fine,grain=fields
    height=3.4*np.tanh(broad*.72)+3.0*np.tanh(medium*.68)+.45*fine
    height+=.07*grain*np.clip(medium+.3,0,1)
    dx=(np.roll(height,-1,1)-np.roll(height,1,1))/.999999
    dz=(np.roll(height,-1,0)-np.roll(height,1,0))/.999999
    terrain=np.stack([height,dx,dz],-1).astype('f4')
    np.save(ROOT/'assets'/'landscape.npy',terrain)
    print('sky sun uv',sx/w,sy/h,'terrain range',float(height.min()),float(height.max()),'maximum grade',float(np.hypot(dx,dz).max()))
    provenance={'sky':{'source':'https://polyhaven.com/a/kloofendal_48d_partly_cloudy_puresky','authors':'Greg Zaal / Jarod Guest','license':'CC0','sun_uv':[sx/w,sy/h],'modifications':'Cloud opacity extracted from chroma; sun removed; artistic sunset and moonlight relighting.'},'stars':{'source':'https://svs.gsfc.nasa.gov/4851/','credit':'NASA/Goddard Space Flight Center Scientific Visualization Studio. Ernie Wright.','license':'Public domain','note':'Deep Star Maps 2020; astronomical catalogue visualization, not a photograph.'},'terrain':{'seed':519,'span_m':512,'resolution':1024,'model':'Art-directed random smooth deposits; not an erosion simulation.'}}
    for name in ['cloud-bank.hdr','stars.exr']:provenance[name+'_sha256']=hashlib.sha256((REF/name).read_bytes()).hexdigest()
    (ROOT/'assets'/'landscape-provenance.json').write_text(json.dumps(provenance,indent=2))

if __name__=='__main__':main()
