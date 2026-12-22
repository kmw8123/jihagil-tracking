"""Decay a learned magnetic correction in the frame of recent IMU motion."""
import numpy as np
from visit_signal.display import series
from .locate import support,follow


def adjust(s,v,inputs,*,brake=False,damp=True,count=2):
    dest,q,votes=inputs
    out=s.copy()
    base=s[:,0]+1j*s[:,1]
    show=base[0]
    target=show
    last=-100
    for i in range(1,len(s)):
        step=v[i]
        if s[i,2]!=s[i-1,2]:
            target=base[i]
            last=-100
        else:
            expected=target+step
            if q[i]>=.6 and votes[i]>=count:
                dist=dest[i]-base[i]
                point=base[i]+dist*min(1.,18./max(abs(dist),1.e-8))
                last=i
                target=.65*expected+.35*point
            elif damp and i-last<24:
                target=.88*expected+.12*base[i]
            else:
                target=base[i]
        if abs(target-base[i])>18.:
            target=base[i]+18.*(target-base[i])/abs(target-base[i])
        vec=target-show
        if brake and i-last<24 and abs(step)>.15:
            along=step/abs(step)
            reverse=min(0.,(vec*along.conjugate()).real)
            vec-=.85*reverse*along
        show+=vec*min(1.,1.5/max(1.e-9,abs(vec)))
        out[i,:2]=show.real,show.imag
    return out


def compare(s,v,r):
    a=support(s,v,series(r,'multi'))
    return dict(baseline=s,short=follow(s,v,a,seconds=4),
             decay=adjust(s,v,a),brake=adjust(s,v,a,damp=False,brake=True),
             both=adjust(s,v,a,brake=True),triple=adjust(s,v,a,brake=True,count=3))
