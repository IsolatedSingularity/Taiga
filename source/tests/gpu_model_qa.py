"""Compare the GPU integrator with the deterministic CPU reference at equal steps."""
from pathlib import Path
import json
import numpy as np
import pygame
from snow import Renderer
from world import SnowParticles
from gpu_snow import GpuSnowParticles

pygame.init()
pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION,3)
pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION,3)
pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK,pygame.GL_CONTEXT_PROFILE_CORE)
pygame.display.set_mode((320,240),pygame.OPENGL|pygame.DOUBLEBUF|pygame.HIDDEN,vsync=0)
r=Renderer((320,240),1.);r.biome_id=-1
metrics=[]
for storm,t0 in [(0.,0.),(1.,60.)]:
    cpu=SnowParticles(1200,seed=720);cpu.ground=r.ground;cpu.storm=storm
    gpu=GpuSnowParticles(r.ctx,r.ground,r.snow,r.landscape,1200,720);gpu.storm=storm
    camera=np.array([-50.,3.33,-70.],dtype='f4')
    for i in range(300):
        camera[2]+=.008
        t=t0+(i+1)/60
        cpu.update(camera,t,1/60);gpu.update(camera,t,1/60)
    actual=gpu.snapshot()
    difference=actual[:,:3]-cpu.positions
    delta=np.linalg.norm(difference,axis=1)
    periodic=difference.copy()
    periodic[:,[0,2]]=(periodic[:,[0,2]]+cpu.span[:,None]*.5)%cpu.span[:,None]-cpu.span[:,None]*.5
    periodic_error=np.linalg.norm(periodic,axis=1)
    velocity=np.linalg.norm(actual[:,3:6]-cpu.velocity,axis=1)
    result={'storm':storm,'position_max_m':float(delta.max()),'periodic_position_max_m':float(periodic_error.max()),'wrap_boundary_disagreements':int(np.count_nonzero(delta>20)),'position_p99_m':float(np.quantile(delta,.99)),
            'velocity_p99_mps':float(np.quantile(velocity,.99)),'gpu_contacts':gpu.contact_count,'cpu_contacts':cpu.contact_count}
    metrics.append(result)
out=Path(__file__).parent/'validation/v8/gpu-model.json'
out.write_text(json.dumps(metrics,indent=2));print(json.dumps(metrics,indent=2))
for m in metrics:
    assert m['position_p99_m']<.003 and m['velocity_p99_mps']<.003
    assert abs(m['gpu_contacts']-m['cpu_contacts'])<max(2,m['cpu_contacts']*.001)
pygame.quit()
