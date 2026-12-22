"""Causal heading alternatives, with explicit fallback on missing rotation vectors."""
import numpy as np
from compass.features import observe

def track_offset(heading,gyro,confidence):
    # Estimate a sustained yaw disagreement from two nonoverlapping 15s changes.
    # The angular offset is already mildly smoothed by the attitude observation.
    rel=heading*np.conj(gyro)
    n=len(rel)
    trust=np.asarray(confidence)>.35
    values=np.cumsum(np.r_[0,trust.astype(int)])
    hits=np.zeros(n,bool)
    if n>60:
        angular=np.angle(rel[30:]*np.conj(rel[:-30]),deg=True)
        a,b=angular[:-30],angular[30:]
        hits[60:]=(a*b>0)&(np.minimum(abs(a),abs(b))>=6.)&(abs(a+b)>=21.)&(
            np.maximum(abs(a),abs(b))<=55.)&(values[61:]-values[:-61]>=54)
    # Require six agreeing observations during the last ten seconds.
    recent=np.cumsum(np.r_[0,hits.astype(int)])
    streak=recent[1:]-recent[np.maximum(0,np.arange(n)-19)]
    # Preserve evidence until signal disappears for 30s.
    accepted=np.maximum.accumulate(np.where(streak>=6,np.arange(n),-1000))
    bad=np.maximum.accumulate(np.where(trust,np.arange(n),-1000))
    reset=np.maximum.accumulate(np.where(np.arange(n)-bad>=60,np.arange(n),-1001))
    return (accepted>=0)&(accepted>reset)

def variants(o,d,a):
    x,hd,conf=observe(a,{**o,'turn':d['turn']})
    use=(conf>.1)&(x[:,-1]>.1)
    def make(mask):
        # Preserve the particle frame at a switch. An angle particle already
        # includes the preceding absolute compass offset.
        changed=mask&~np.r_[False,mask[:-1]]
        idx=np.maximum.accumulate(np.where(changed,np.arange(len(mask)),0))
        anchor=np.exp(1j*np.angle(d['az'][idx]))
        if len(mask) and mask[0]:anchor[idx==0]=1.+0j
        return dict(d,gyro=np.where(mask,hd*anchor.conj(),d['gyro']),
                    az=np.where(mask,conf*anchor,d['az']))
    flag=track_offset(hd,d['gyro'],conf)
    return dict(base=d,direct=make(use),adaptive=make(flag&use)),flag&use
