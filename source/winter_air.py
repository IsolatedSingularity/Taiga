"""Low-cost winter-air variations, shared by rendering and sound mixing.

Observation-informed artistic envelopes, not a forecast or microphysics solver.
The existing particle trajectories and population remain unchanged.
"""
from dataclasses import dataclass
from world import slow_noise,sun_state

def ramp(a,b,x):
    f=max(0.,min(1.,(x-a)/(b-a)));return f*f*(3.-2.*f)

@dataclass(frozen=True)
class WinterAir:
    crystals:float
    fog:float
    drift:float
    @classmethod
    def sample(cls,t,gust,storm,sky_time):
        daylight=sun_state(sky_time)[1]
        calm=1.-ramp(.18,.55,gust)
        # Clear, calm intervals carry finer glints; sheltered cold air can haze.
        crystals=calm*(1.-storm)*(.35+.65*slow_noise(t/43.+8.))
        fog=calm*(1.-storm)*(1.-daylight)*(.18+.65*slow_noise(t/67.+2.))
        # Snow already on the ground can obscure the view without new snowfall.
        drift=ramp(.48,.92,gust)*(.25+.75*storm)*(.45+.55*slow_noise(t/17.+14.))
        return cls(crystals,fog,drift)
