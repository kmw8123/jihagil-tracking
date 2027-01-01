"""Optional causal correction using only relative OS fix displacement."""
import numpy as np

def pace(path,t,obs):
    out=np.zeros_like(path)
    if len(obs)==0:
        return path.copy(),0
    g=obs.copy()
    base=g[0,2:4].copy()
    g[:,2:4]-=base
    metres=(g[:,2]+1j*np.cos(np.deg2rad(base[0]))*g[:,3])*111195
    rx=np.maximum.accumulate(g[:,1])*1.e-9
    meas=g[:,0]*1.e-9
    gain=1.
    count=0
    consumed=-1
    for i in range(1,len(t)):
        gain=1.+(gain-1.)*np.exp(-.5/8.)
        stop=rx.searchsorted(t[i],side="right")
        for j in range(consumed+1,stop):
            if meas[j]<10 or t[i]-meas[j]>2.5 or g[j,4]>20:
                continue
            ix=np.flatnonzero((meas[:j]>=meas[j]-10)&(meas[:j]<=meas[j]-6)&(g[:j,4]<=20))
            if not len(ix):
                continue
            k=ix[0]
            if j-k<3 or meas[k]<2:
                continue
            # Only two endpoints with coherent intermediate fixes. No north or
            # building alignment and no raw position replacement.
            changes=np.abs(np.diff(metres[k:j+1]))
            d=abs(metres[j]-metres[k])
            if d<3 or d>2.3*(meas[j]-meas[k]) or d<.78*changes.sum():
                continue
            u,v=np.searchsorted(t[:i+1],meas[[k,j]],side="right")-1
            if u<0 or v<=u:
                continue
            a=abs(path[v]-path[u])
            if a<3 or a<.82*abs(np.diff(path[u:v+1])).sum():
                continue
            if not .5<d/a<1.75:
                continue
            gain=.8*gain+.2*np.clip(d/a,.8,1.2)
            count+=1
        consumed=stop-1
        out[i]=out[i-1]+(path[i]-path[i-1])*gain
    return out,count
