"""Bounded history for current radio candidates, one sample at a time."""
from collections import deque
import json
import numpy as np
from threadpoolctl import threadpool_limits
from .recent_scans import clusters,features,ranked
from .transfer_data import observe,Events
from .transfer_fusion import load_map,weights
from .trust_eval import pm,trained,ROOT
from .trust_display import Blend,replay


class OnlineEvidence:
    """Input is one ranked scan or None and the last half second of motion."""
    def __init__(self):
        self.buf=deque(maxlen=6)
        self.tick=-1
        self.travel=0j
        self.distance=0.
        self.good=False

    def step(self,move,event=None):
        if not np.isscalar(move) or not np.isfinite(move):
            raise ValueError('Invalid pedestrian movement')
        if event is not None:
            event=np.asarray(event,dtype=float)
            if event.shape!=(4,7) or not np.isfinite(event).all():
                raise ValueError('One scan with four slots expected')
        self.tick+=1
        self.travel+=move
        self.distance+=abs(move)
        if event is not None:
            self.buf.append((self.tick,self.travel,event.copy()))
            tick,travel,history=map(np.asarray,zip(*self.buf))
            # Use the true elapsed tick gaps and the same six support locations.
            # Only the last row is consumed. Gaps over 20 s already saturate the
            # 20 s gap feature and exceed the 16 s support window. Bound indexing.
            rel=np.r_[0,np.cumsum(np.minimum(np.diff(tick),40))]
            path=np.zeros(rel[-1]+1,complex)
            path[rel]=travel
            z,f,x,available=clusters(history,rel,path)
            self.good=bool(available[-1])
            self.f=f[-1]
            self.z=z[-1]
            self.x=x[-1]
            self.anchor=self.travel
            self.anchor_dist=self.distance
        if self.good and self.tick-self.buf[-1][0]<=10:
            lag=self.tick-self.buf[-1][0]
            delta=self.travel-self.anchor
            feat=np.r_[self.x,lag*.5,abs(delta),self.distance-self.anchor_dist]
            return self.z+delta,self.f,feat,True
        return 0j,np.nan,np.zeros(25),False


def single_scan(ev,index):
    use=ev.row==index
    return Events(ev.t[index:index+1],ev.source[use],np.zeros(int(use.sum()),int),
                  ev.power[use],ev.mag[index:index+1])


def verify(job,mode):
    d=pm.load(pm.cache(job,mode))
    b=pm.load(pm.final_file(job,mode))['screen']
    ev=observe(job,mode,d['start'][0])
    n=min(len(d['t']),180)
    t=d['t'][:n]
    v=d['active'][:n]
    keys=load_map(job[0])
    models=weights()
    trust=trained()['augmented']
    ticks,pack=ranked(ev,t,*keys,models)
    ref=features(None if pack is None else pack[1],ticks,v)
    prob=np.zeros(n)
    if ref[3].any():prob[ref[3]]=trust.predict_proba(ref[2][ref[3]])[:,1]
    goal=replay(b[:n],v,d['take'][:n],(ref[0],ref[1],prob,ref[3]),d['ref'].item())
    feed=OnlineEvidence()
    view=Blend(d['ref'].item())
    hmax=0
    emitted=[]
    nscan=0
    # Independent callback path. No scan or IMU sample after the current tick is supplied.
    for i,now in enumerate(t):
        e=None
        j=ev.t.searchsorted(now,side='right')-1
        if j>=0 and ev.t[j]>now-.5:
            _,a=ranked(single_scan(ev,j),np.array([now]),*keys,models)
            e=a[1,0]
            nscan+=1
        z,f,x,ok=feed.step(v[i],e)
        hmax=max(hmax,len(feed.buf))
        np.testing.assert_allclose(x,ref[2][i],atol=1.e-6,rtol=0.)
        np.testing.assert_allclose([z,f],[ref[0][i],ref[1][i]],equal_nan=True,atol=1.e-6,rtol=0.)
        q=trust.predict_proba(x[None,:])[0,1] if ok else 0.
        emitted.append(view.step(b[i],v[i],d['take'][i] or not ok,z,f,q))
    np.testing.assert_allclose(emitted,goal,atol=1.e-5,rtol=0.,equal_nan=True)
    return n,nscan,hmax,float(np.nanmax(np.abs(np.array(emitted)-goal)))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        table={}
        for m in pm.MODES:
            n,s,b,e=np.array([verify(j,m) for j in pm.jobs() if j[2]==0]).T
            table[m]=dict(walks=len(n),ticks=int(n.sum()),scans=int(s.sum()),
                          max_buffer=int(b.max()),max_view_delta_m=float(e.max()))
            print(m,table[m],flush=True)
        (ROOT/'trust-stream.json').write_text(json.dumps(table,indent=2),'utf8')
