"""Bake original crystal silhouettes, volumetric cloud noise, and a scattering LUT.

All are reproducible local assets. No photographs or reference-game assets are used.
"""
from pathlib import Path
import math
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw

ROOT=Path(__file__).parent/'assets'
rng=np.random.default_rng(261028)


def cloud_volume():
    n=96
    def field(sigma):
        a=gaussian_filter(rng.normal(size=(n,n,n)),sigma,mode='wrap')
        return a/a.std()
    coords=np.stack(np.meshgrid(*([np.arange(n)/n]*3),indexing='ij'),-1).reshape(-1,3)
    def worley(count):
        tree=cKDTree(rng.random((count,3)),boxsize=1.)
        d=tree.query(coords,workers=1)[0].reshape(n,n,n)
        return np.clip(1.-d*count**(1/3),0,1)
    billows=worley(220)
    fine=worley(1600)
    base=np.clip(.43+.14*field(8)+.07*field(3)+.26*billows,0,1)
    detail=np.clip(.32+.30*fine+.06*field(1.2),0,1)
    volume=np.stack([base,detail],axis=-1)
    np.save(ROOT/'cloud-volume.npy',np.uint8(volume*255))
    print('cloud volume',volume.shape,flush=True)


def crystal_atlas():
    cell=192
    atlas=Image.new('L',(cell*4,cell*4),0)
    for k in range(16):
        im=Image.new('L',(cell,cell),0)
        d=ImageDraw.Draw(im)
        def point(c,r,a):return(c[0]+r*math.cos(a),c[1]+r*math.sin(a))
        if k<4:
            angles=np.sort(rng.uniform(0,math.tau,7))
            pts=[point((96,96),rng.uniform(38,78),a) for a in angles]
            d.polygon(pts,fill=220)
            d.line([pts[0],(96,96),pts[3]],fill=150,width=8)
        elif k<8:
            if k==6:
                d.polygon([(64,43),(92,32),(126,143),(99,157)],fill=205)
                d.line([(83,42),(111,143)],fill=130,width=7)
            else:
                a0=rng.uniform(0,math.tau)
                pts=[point((96,96),73,a0+a*math.pi/3) for a in range(6)]
                d.polygon(pts,fill=135)
                d.line(pts+[pts[0]],fill=250,width=10)
                for a in range(6):d.line([(96,96),pts[a]],fill=230,width=5)
        else:
            pieces=1 if k<12 else 3
            for j in range(pieces):
                c=(96+rng.uniform(-24,24),96+rng.uniform(-24,24))
                radius=rng.uniform(52,76) if pieces==1 else rng.uniform(36,57)
                rotation=rng.uniform(0,math.tau)
                for arm in range(6):
                    a=rotation+arm*math.pi/3
                    length=radius*rng.uniform(.78,1.)
                    tip=point(c,length,a)
                    d.line([c,tip],fill=240,width=7)
                    for fraction in [.38,.62,.79]:
                        b=point(c,length*fraction,a)
                        for side in [-1,1]:
                            end=point(b,length*(1.-fraction)*.65,a+side*math.pi/3)
                            d.line([b,end],fill=int(rng.uniform(175,255)),width=5)
                d.ellipse((c[0]-9,c[1]-9,c[0]+9,c[1]+9),fill=235)
        atlas.paste(im,((k%4)*cell,(k//4)*cell))
    atlas=atlas.resize((256,256),Image.Resampling.LANCZOS)
    rgba=Image.new('RGBA',atlas.size,(255,255,255,255));rgba.putalpha(atlas)
    rgba.save(ROOT/'crystals.png')
    print('crystal atlas',flush=True)


def atmosphere_lut():
    """Spherical single scattering, RGB Rayleigh + Mie + ozone extinction.

    24 midpoint view steps, 12 sunlight steps, Earth shadow. Not Bruneton's full
    multiple-scattering model. A small broad skylight term is added at runtime.
    Layout z=sun elevation, y=view azimuth cosine, x=sqrt(view elevation).
    Distances are km; sea-level coefficients are km^-1.
    """
    nx,ny,nz=96,48,40
    earth=6360.;top=6460.
    beta_r=np.array([.005802,.013558,.033100])
    beta_m=np.array([.003996]*3)
    beta_o=np.array([.000650,.001881,.000085])
    hy=(np.arange(nx)/(nx-1))**2
    ca=np.linspace(-1,1,ny)
    yy,xx=np.meshgrid(hy,ca)
    hor=np.sqrt(1.-yy**2)
    rd=np.stack([hor*np.sqrt(1.-xx**2),yy,hor*xx],-1).reshape(-1,3)
    origin=np.array([0.,earth+.002,0.])
    b=rd@origin
    ray_length=-b+np.sqrt(b*b+top*top-origin@origin)
    delta=ray_length/24.
    lut=np.zeros((nz,ny,nx,3),dtype='f4')
    for iz,elevation in enumerate(np.linspace(-18,6,nz)):
        el=np.deg2rad(elevation)
        sun=np.array([0.,np.sin(el),np.cos(el)])
        mu=rd@sun
        phase_r=3./(16*np.pi)*(1+mu*mu)
        g=.76
        phase_m=(1-g*g)/(4*np.pi*np.maximum(1+g*g-2*g*mu,.01)**1.5)
        optical=np.zeros((len(rd),3))
        total=np.zeros_like(optical)
        for iv in range(24):
            p=origin+rd*((iv+.5)*delta[:,None])
            h=np.linalg.norm(p,axis=1)-earth
            density=np.stack([np.exp(-h/8.),np.exp(-h/1.2),np.maximum(0.,1.-np.abs(h-25.)/15.)],-1)
            segment=density*delta[:,None]
            optical+=segment*.5
            ps=p@sun
            length=-ps+np.sqrt(ps*ps+top*top-np.sum(p*p,axis=1))
            sunlight=np.zeros_like(optical)
            for il in range(12):
                lp=p+sun*(length*(il+.5)/12.)[:,None]
                lh=np.linalg.norm(lp,axis=1)-earth
                sunlight+=np.stack([np.exp(-np.maximum(lh,0.)/8.),np.exp(-np.maximum(lh,0.)/1.2),np.maximum(0.,1.-np.abs(lh-25.)/15.)],-1)*(length/12.)[:,None]
            closest=np.sum(p*p,axis=1)-np.minimum(ps,0.)**2
            visible=(closest>earth*earth)
            tau=optical+sunlight
            transmission=np.exp(-tau[:,0,None]*beta_r-tau[:,1,None]*beta_m*1.1-tau[:,2,None]*beta_o)
            scattering=segment[:,0,None]*beta_r*phase_r[:,None]+segment[:,1,None]*beta_m*phase_m[:,None]
            total+=transmission*scattering*visible[:,None]*18.
            optical+=segment*.5
        lut[iz]=total.reshape(ny,nx,3)
        if iz%10==0:print('atmosphere slice',iz,'/',nz,flush=True)
    np.save(ROOT/'atmosphere.npy',lut.astype('f2'))
    print('atmosphere',lut.shape,float(lut.max()),flush=True)


if __name__=='__main__':
    cloud_volume();crystal_atlas();atmosphere_lut()
