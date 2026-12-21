import numpy as np
from world import SceneCycle,WeatherField,SnowParticles,SNOW_SPECIES,landscape_data

def test_sky_selection_is_continuous_including_interruptions():
    c=SceneCycle()
    c.cycle();c.update(6.)
    before=(c.time,c.storm)
    c.cycle()
    assert (c.time,c.storm)==before
    c.update(24.)
    assert c.time==1440 and c.storm==0
    c.cycle();c.update(12.)
    assert c.time==1440 and abs(c.storm-.5)<1e-8
    c.update(12.);assert c.storm==1
    c.cycle();c.update(24.)
    assert c.time==0 and c.storm==0

def test_storm_has_stronger_variable_wind_without_clock_reset():
    calm=[WeatherField.sample(t) for t in np.linspace(0,25,51)]
    storm=[WeatherField.sample(t,1.) for t in np.linspace(0,25,51)]
    assert np.mean([s.gust for s in storm])>np.mean([s.gust for s in calm])+.4
    assert np.ptp([s.gust for s in storm])>.02
    p=SnowParticles(1000);camera=np.array([0,0,0])
    p.update(camera,10.,1/60);old=p.positions.copy();tick=p.sim_time
    p.storm=1.;p.update(camera,10+1/60,1/60)
    assert p.sim_time>tick and np.quantile(np.linalg.norm(p.positions-old,axis=1),.9)<.3

def test_snow_populations_and_landscape_provenance_are_distinct():
    p=SnowParticles(10000)
    assert len(SNOW_SPECIES)==3 and np.unique(p.species).size==3
    assert np.median(p.packed[p.fresh,6])>np.median(p.packed[p.salt,6])*2
    assert np.mean(p.packed[p.fresh,7]>=12)>.85
    land=landscape_data()
    assert land.shape==(1024,1024,3)
    assert np.ptp(land[:,:,0])>10
    assert np.max(np.hypot(land[:,:,1],land[:,:,2]))<.65
