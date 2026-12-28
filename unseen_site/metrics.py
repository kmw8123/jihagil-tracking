import numpy as np
from tracking.train import xy

def score(t,pred,y):
    times=y[1:,0]; j=t.searchsorted(times,side='right')-1
    valid=(j>=0)&(times-t[j]<=.501)&np.isfinite(pred[j]).all(1)
    target=xy(y[1:],y[0,1:3])
    d=np.linalg.norm(target-pred[j,:2],axis=1)
    same=(pred[j,2]==y[1:,3])&valid
    return np.c_[np.where(valid,d,np.inf),same,np.diff(y[:,3])!=0,times-y[0,0]]

def stats(group):
    e=np.vstack(group);d,lev,trans,age=e.T
    same=lev==1; good=np.isfinite(d);hit=(d<=5)&same
    numbers=dict(points=len(e),walks=len(group),hit5=int(hit.sum()),hit3=int(((d<=3)&same).sum()),
        floor=int(same.sum()),missing=int((~good).sum()),xy_only=int(((d>5)&same).sum()),
        floor_only=int(((d<=5)&~same).sum()),both=int(((d>5)&~same&good).sum()),
        transition=int(trans.sum()),transition5=int((hit&(trans>0)).sum()),
        pct5=round(100*hit.mean(),3),median_m=round(float(np.median(d[good])),3) if good.any() else None,
        p90_m=round(float(np.percentile(d[good],90)),3) if good.any() else None,
        first_minute=int((age<=60).sum()),first_minute5=int((hit&(age<=60)).sum()))
    assert len(e)==sum(numbers[k] for k in ('missing','xy_only','floor_only','hit5','both'))
    return numbers
