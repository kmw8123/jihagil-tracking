"""Learn local velocity cues from 3-D trunk acceleration and turns."""
import numpy as np
from experiments.domestic_heading.heading import _fixed_rotation,_stream,_unit
from .motion import LAG

def body(acc,gyro,t,head,lag):
    gt,gr,r=_fixed_rotation(gyro)
    at,ar,av=_stream(acc)
    j=np.searchsorted(gt,at,side="right")-1
    # Pair each accelerometer sample only with a gyro already delivered
    # when that sample arrived. A later gyro must not rewrite the pairing.
    j=np.minimum(j,np.searchsorted(gr,ar,side="right")-1)
    good=j>=0
    j=j[good]
    arrival=np.maximum(ar[good],gr[j])
    u=at[good]
    b=np.einsum("ijk,ik->ij",r[j],av[good])
    out=[]
    for i,ti in enumerate(t):
        center=ti-.25
        deadline=ti+lag*.5
        k=np.searchsorted(gt,center,side="right")-1
        k=min(k,np.searchsorted(gr,deadline,side="right")-1)
        l=np.searchsorted(u,center-1.5)
        e=min(np.searchsorted(u,center+1.5),np.searchsorted(arrival,deadline,side="right"))
        if k<0 or e-l<15:
            out.append(np.zeros(23))
            continue
        a=b[l:e]
        dt=u[l:e]-center
        up=_unit(a.mean(axis=0))
        side=_unit(np.cross(-r[k,:,2],up))
        W=np.column_stack([side,np.cross(up,side),up])
        h=(a-a.mean(0))@W
        mid=h[abs(dt)<.5]
        if len(mid)<3:
            mid=h
        hi=min(len(t),i+lag+1,i+3)
        course=head[max(i-2,0):hi]
        yaw=np.angle(course[-1]/course[0])
        coherence=abs(np.mean(course))
        # Fundamental gait frequency in world-vertical acceleration.
        freq=np.arange(1.3,2.61,.1)
        weights=np.hanning(len(h))
        spec=np.exp(-2j*np.pi*freq[:,None]*dt)@(h*weights[:,None])/weights.sum()
        best=spec[np.argmax(abs(spec[:,2]))]
        z=best[:2]*np.conj(best[2])/max(1.e-5,abs(best[2]))
        out.append(np.r_[h.std(0),mid.std(0),np.mean(abs(np.diff(h,axis=0)),axis=0),
                         np.mean(h[:,2,None]*h[:,:2],axis=0),
                         mid.mean(0),abs(best),z.real,z.imag,abs(yaw),1-coherence])
    return np.asarray(out)

def extra(a,x):
    return {name:body(a["acc"],a["gyro"],a["t"],x["head"],lag)
            for name,lag in (("fast",0),("slow",LAG))}
