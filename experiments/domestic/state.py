"""Pressure-aware, causal mixed walking and passive travel estimator."""
import numpy as np
from .learn import climbing, activity, carry, speeds
from .motion import integrate,LAG

def slope_window(baro,t):
    # The actual receipt time (not the observation timestamp) decides availability.
    z=-8434.5*np.log(baro[:,2]/1000.)
    j=np.searchsorted(np.maximum.accumulate(baro[:,1]),t*1.e9,side="right")-1
    lag=np.maximum(j,0)
    stop=baro[lag,0]*1.e-9
    prev=np.maximum(np.searchsorted(baro[:,0]*1.e-9,stop-3.5),0)
    dt=stop-baro[prev,0]*1.e-9
    return np.where((j>0)&(dt>=1.)&(t-stop<4.5),
                    np.clip((z[lag]-z[prev])/np.maximum(dt,.01),-1.,1.),0.)

def local_state(x):
    # Rely on pressure for carried motion only if sustained for multiple samples.
    # Recent lagged pressure is used for the first pass. Re-estimate interval
    # speed on the second pass with the more local, delayed packets.
    v=np.abs(x["slope"])
    return np.clip((v-.09)/.15,0,1)

def transport(v,z,slope,ratio):
    quiet=np.clip((1.05-z[:,0])/.55,0.,1.)
    active=quiet*np.clip((slope-.065)/.095,0.,1.)
    return v+active*(np.clip(slope,.0,.36)*ratio-v)

def variants(fit,x):
    models,ratio,_=fit
    z=x["late"]
    fresh=x["now"]
    h=abs(x["slope"])
    flag=local_state(x)
    pairs=speeds(models,x)
    for name,(v0,v1) in pairs.items():
        yield name+"/raw",integrate(x,v0,v0)
        yield name+"/refine",integrate(x,v0,v1)
        if name=="cadence":
            continue
        # Nominal 30-degree slope is an explicit physical hypothesis, not an
        # imported map or a known facility. Keep this variant separate.
        r=np.sqrt(3.)
        late=transport(v1,z,z[:,21],r)
        yield name+"/incline", integrate(x,v0,late)
        now=transport(v0,fresh,h,r)
        yield name+"/hold", integrate(x,now,late)
        if name in ("tree","ridge","blend"):
            # Cadence determines horizontal stride when climbing.
            stair=pairs["stride"][1]
            mix=climbing(z)*activity(z)
            hybrid=transport(v1+mix*(stair-v1),z,z[:,21],r)
            yield name+"/stair", integrate(x,now,hybrid)
            active=activity(fresh)*flag
            pace=pairs["stride"][0]
            beta=models["stride"][1].beta
            stair0=pace*beta[1]/max(.01,beta[0])
            limited=now+active*(stair0-now)
            yield name+"/project",integrate(x,limited,hybrid)
        if ratio is not None:
            yield name+"/measured", integrate(x,transport(v0,fresh,h,ratio),
                                             transport(v1,z,z[:,21],ratio))
