"""Registered RF only. This layer never reads GPS, speed or heading."""
import numpy as np
from ..radio import minimum


def edge(anchors,registered):
    if len(registered)!=1:return None
    fl=next(iter(registered))
    opts=[]
    for f in (fl-1,fl+1):
        ids=sorted(anchors.get(fl,{}).keys() & anchors.get(f,{}).keys())
        if ids:opts.append((fl,f,ids))
    return opts[0] if len(opts)==1 else None


def new_signals(t,events):
    j=0
    for tm in t:
        best=None
        while j<len(events) and events[j][0]<=tm:
            stamp,z,fl,db=events[j];j+=1
            if tm-stamp<=2.5 and (best is None or db>best[3]):best=(stamp,z,fl,db)
        yield best


def infer(t,ok,base,events,registered,anchors,model):
    out=base.copy()
    side=edge(anchors,registered)
    history=[]
    ready=away=False
    pending=None
    last=None
    baro=bool(ok[0])
    for i,(tm,obs) in enumerate(zip(t,new_signals(t,events),strict=True)):
        baro=baro or bool(ok[i+1])
        vote=flip=0
        valid=np.isfinite(base[i]).all()
        if side and not baro and valid and base[i,2]==side[0]:
            origin,dest,keys=side
            if obs is not None and obs[2]==origin:
                stamp,pos,_,db=obs
                p=float(np.interp(db,model.X_thresholds_,model.y_thresholds_))
                vote=1 if p>=.8 else -1 if p<=.2 else 0
                if vote==0:pending=None
                elif not pending or vote!=pending[0] or stamp-pending[1]>12:
                    pending=(vote,stamp)
                elif stamp-pending[1]>=1:
                    if vote==1:
                        if away:
                            since,z=last
                            if stamp-since>=minimum(anchors,dest,origin,z,pos):
                                away=False
                                flip=1
                        if not away:ready=True
                    elif ready and not away:
                        since,z=last
                        dt,k=min((abs(z-anchors[origin][k])/3+2,k) for k in keys)
                        if stamp-since>=dt:
                            away=True
                            ready=False
                            last=(stamp,anchors[dest][k])
                            flip=-1
                    pending=None
                if vote==1 and not away:last=(stamp,pos)
            if away:out[i,2]=dest
        history.append((int(baro),None if obs is None else obs[2],vote,flip))
    return out,history
