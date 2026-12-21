"""Behavior checks for the coupled environment, beyond shader compilation."""
import math
import numpy as np
from world import weather, wind_state, sun_state, dune_height, dune_gradient, curl_field, SnowParticles, Footprints

def test_wind_has_lulls_strong_fronts_and_direction_changes():
    states=[wind_state(t) for t in np.linspace(0,1200,2401)]
    g=np.array([s[0] for s in states])
    v=np.array([s[1] for s in states])
    assert np.quantile(g,.1)<.14 and np.quantile(g,.95)>.7
    assert np.max(np.linalg.norm(v,axis=1))>5.
    assert np.ptp(np.unwrap(np.arctan2(v[:,1],v[:,0])))>.35
    # Several quiet gaps, no discontinuities at the event block boundaries.
    for t in [110,220,330,440]:assert abs(weather(t+.001)-weather(t-.001))<.001

def test_curl_field_is_divergence_free_and_spatially_varied():
    p=np.random.default_rng(1).uniform(-20,20,(100,3))
    div=np.zeros(100);e=1e-4
    for axis in range(3):
        delta=np.eye(3)[axis]*e
        div+=(curl_field(p+delta,17.)[:,axis]-curl_field(p-delta,17.)[:,axis])/(2*e)
    assert np.max(np.abs(div))<1e-7
    v=curl_field(p,17.)
    assert np.std(v,axis=0).min()>.6
    assert np.any(v[:,0]<-.5) and np.any(v[:,0]>.5)

def test_dunes_have_walkable_slopes_and_multiple_scales():
    x,z=np.meshgrid(np.linspace(-150,150,301),np.linspace(-150,150,301))
    h=dune_height(x,z);s=dune_gradient(x,z)
    assert np.isfinite(h).all() and np.isfinite(s).all()
    # v4 explicitly expands the former 1.6-3.5 m terrain envelope.
    assert 9.<np.ptp(h)<16.
    assert np.max(np.linalg.norm(s,axis=-1))<.65
    fine=dune_height(np.linspace(0,5,501),0)
    assert np.max(np.abs(np.diff(fine)))<.01

def test_sun_changes_continuously_into_twilight_and_stays_night():
    elevations=np.array([np.arcsin(sun_state(t)[0][1]) for t in np.linspace(0,1800,1801)])
    assert np.all(np.diff(elevations)<=1e-7)
    assert abs(np.rad2deg(elevations[0])-6)<1e-5
    assert abs(np.rad2deg(elevations[-1])+18)<1e-5
    assert sun_state(0)[2]==0 and sun_state(1440)[2]==1

def test_particles_have_inertia_local_motion_and_surface_contact():
    p=SnowParticles(1200)
    camera=np.array([0,1.8,0])
    p.reset(camera)
    for i in range(180):p.update(camera,45+i/60,1/60)
    assert p.contact_count>100
    assert np.isfinite(p.packed).all()
    assert np.std(p.velocity[~p.salt,2])>.25
    assert np.any(p.velocity[~p.salt,1]>.1) and np.any(p.velocity[~p.salt,1]<-.3)
    before=p.velocity.copy();p.update(camera,48.,1/120)
    assert np.quantile(np.linalg.norm(p.velocity-before,axis=1),.9)<.5

def test_particle_substeps_are_consistent():
    a=SnowParticles(400);b=SnowParticles(400);camera=np.array([0,1.8,0])
    a.update(camera,30.,1/30)
    b.update(camera,30.-1/60,1/60);b.update(camera,30.,1/60)
    np.testing.assert_allclose(a.positions,b.positions,atol=2e-6)

def test_footprints_stay_in_world_space_and_fill_faster_in_gusts():
    a=Footprints();a.stamp(0,0,0,0,.8)
    assert a.height.max()>.7 and 5<np.count_nonzero(a.height)<60
    old=a.height.copy();a.follow([8,0])
    # Moving the window shifts the existing imprint, not the world location.
    np.testing.assert_allclose(a.height[:,192:384],old[:,384:576],atol=1e-6)
    calm=Footprints();calm.height[:]=a.height;calm.count=1
    a.erode(30,1);calm.erode(30,.05)
    assert a.height.max()<calm.height.max()*.6
    a.follow([1000,1000]);assert np.count_nonzero(a.height)==0
