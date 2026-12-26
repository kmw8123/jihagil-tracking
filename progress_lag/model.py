"""Time-integrated speed residuals. Only the two training groups are used here."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np

from graph_walker import dev, data, freeze, pace
from pace_sources import wu
from pace_transfer import model as mixed
from pace_blend.model import folds, block
from lift_inertial.review import stamp
from lift_inertial.run import save

HERE=Path(__file__).resolve().parent
DT=.25
def require(ok,message):
    if not ok:
        raise ValueError(message)

def compact_hash(v):
    return sha256(np.asarray(v,'<f8').tobytes()).hexdigest()

def moving_moments(v,ok,width):
    # Clear only our own extra history at a gap. The comparison speed is frozen.
    t=np.arange(len(ok))
    start=np.maximum(np.maximum.accumulate(np.where(ok,-1,t))+1,t+1-width)
    total=np.vstack((np.zeros((1,v.shape[1])),np.cumsum(np.where(ok[:,None],v,0.),axis=0)))
    return (total[1:]-total[start])/np.maximum(1,t-start+1)[:,None]

def signals(model,x,ok):
    require(x.shape==(len(ok),24) and np.isfinite(x).all(),'Invalid IMU features')
    moving=ok&(x[:,0]>=.14)
    raw=np.where(moving,np.clip(model.predict(x),.45,1.85),0.)
    smoothed=pace.speed((DT*np.arange(1,len(x)+1),x,None,ok,None),model)
    # Present amplitude, periodicity, ratio of hand rotation to translation, and
    # carry-agnostic history. All summaries end at the current sample.
    k=np.log1p(np.maximum(x[:,[0,1,2,4,5,6,8,9,10,12,13,14,16,17,18,22,23]],0.))
    ratio=np.log((.1+x[:,4])/(.1+x[:,12]))
    c=np.column_stack([raw,smoothed,raw-smoothed,moving,ratio,x[:,[3,7,11,15,19,20,21]],k])
    hist=moving_moments(c,ok,16)
    delta=moving_moments(c,ok,4)-hist
    z=np.column_stack([c,hist,delta,raw*hist[:,4],hist[:,5]*hist[:,9],hist[:,9]**2])
    return smoothed,raw,z,moving

def intervals(t,left,right,speed,good):
    """For each reference interval, return its exact overlap with (t-.25,t]."""
    v=np.asarray(speed)
    keep=np.isfinite(v)&(v>=0)&(v<3)&(left>=t[0]-DT-1e-8)&(right<=t[-1]+1e-8)&(right>left+.01)
    lo=left[keep,None];hi=right[keep,None]
    mass=np.maximum(0,np.minimum(hi,t)-np.maximum(lo,t-DT))
    complete=(abs(mass.sum(1)-(hi-lo)[:,0])<1.e-7)&(mass[:,~good].sum(1)<1.e-8)
    return (mass/(hi-lo))[complete],v[keep][complete]

def reference(t,truth,good,source):
    windows=[]
    if source=='graph':
        times=truth.time
        lengths=np.linalg.norm(np.diff(truth.points,axis=0),axis=1)
        d=np.diff(times)
        require((d>0).all(),'Reference time order')
        valid=(lengths>0)&(lengths/d<3.)
        lengths=np.where(valid,lengths,0.)
        sizes=(1,2,4)
    else:
        require(source=='optical' and len(truth)==len(t),'Expected optical velocity')
        times=np.r_[0.,t]
        valid=np.isfinite(truth)&(truth>=0)&(truth<3.)
        lengths=np.where(valid,truth*DT,0.)
        sizes=(8,20,40,80)
    totals=np.r_[0.,lengths.cumsum()]
    bad=np.r_[0,(~valid).cumsum()]
    for width in sizes:
        # Offset consecutive windows by 1 s for WU, one reference for FF.
        starts=np.arange(0,len(times)-width,4 if source=='optical' else 1)
        ends=starts+width
        clean=bad[ends]==bad[starts]
        lo,hi=times[starts],times[ends]
        y=np.where(clean,(totals[ends]-totals[starts])/(hi-lo),np.nan)
        mat,target=intervals(t,lo,hi,y,good)
        if len(target):
            windows.append((mat,target,np.full(len(target),1./len(target))))
    require(bool(windows),'No clean intervals')
    return tuple(np.concatenate(part) for part in zip(*windows))

class Calibration:
    def __init__(self,features,weights):
        self.mean,self.std=features
        self.weights=weights
    def design(self,z,moving):
        return np.column_stack([np.ones(len(z)),np.clip((z-self.mean)/self.std,-4,4)])*moving[:,None]
    def apply(self,model,x,ok):
        base,raw,z,moving=signals(model,x,ok)
        change=np.clip(self.design(z,moving)@self.weights,-.25,.25)
        return np.where(moving,np.clip(base+change,.45,1.85),0.)
    def fingerprint(self):
        return compact_hash(np.r_[self.mean,self.std,self.weights])

def solve(groups):
    valid=np.vstack([z[moving] for _,_,z,moving,*rest in groups])
    cal=Calibration((valid.mean(0),np.maximum(valid.std(0),.025)),None)
    predictors=[];residuals=[];weights=[];counts={}
    for source,base,z,moving,t,y,ok,scale in groups:
        m,target,w=reference(t,y,ok,source)
        predictors.append(m@cal.design(z,moving))
        residuals.append(target-m@base)
        weights.append(w*scale/w.sum())
        counts[source]=counts.get(source,0)+len(w)
    design,y,w=map(np.concatenate,(predictors,residuals,weights))
    require(np.isclose(w.sum(),1.) and np.isfinite(y).all(),'Relative source weights')
    a=design.T*w
    cal.weights=np.linalg.solve(a@design+.02*np.eye(design.shape[1]),a@y)
    return cal,counts

def fit():
    fg,fo=folds()
    g,o=list(mixed.graph_rows()),list(mixed.optical_rows())
    graph=[(pace.prepare(obs),y) for _,obs,y in data.load_development()]
    optical=list(wu.batches('train'))
    require(len(graph)==len(g)==42 and len(o)==len(optical)==73,'Split')
    groups=[]
    signatures=[]
    for j in range(4):
        part=mixed.fit([block(g,fg!=j),block(o,fo!=j)])
        signatures.append(freeze.digest(part))
        for i in np.flatnonzero(fg==j):
            (t,x,h,ok,origin),y=graph[i]
            base,_,z,moving=signals(part,x,ok)
            groups.append(('graph',base,z,moving,t,y,ok,.5/len(graph)))
        for i in np.flatnonzero(fo==j):
            b=optical[i]
            base,_,z,moving=signals(part,b.x,b.imu_ok)
            groups.append(('optical',base,z,moving,b.t,b.y,b.imu_ok,.5*b.weight.sum()/8))
    cal,counts=solve(groups)
    full=mixed.fit([mixed.stack(g),mixed.stack(o)])
    before=freeze.train_one()
    history=json.loads((HERE.parent/'pace_transfer/distance.json').read_text('utf8'))
    ids={'original':freeze.digest(before),'joint':freeze.digest(full)}
    require(all(history['weights'][k]==v for k,v in ids.items()),'Reference fit changed')
    record=dict(training={'graph':len(graph),'optical':len(optical),'opticalPersons':8},windows=counts,
                folds=signatures,prior=ids,parameters=len(cal.weights),adjustment=cal.fingerprint())
    return before,full,cal,record

def speeds(baseline,joint,cal,x,ok):
    a=pace.speed((DT*np.arange(1,len(x)+1),x,None,ok,None),baseline)
    b,raw,_,_=signals(joint,x,ok)
    return dict(original=a,joint=b,instant=raw,integral=cal.apply(joint,x,ok))

def lock():
    files=['PLAN.md','model.py','replay.py','evaluate.py','../pace_transfer/model.py',
           '../pace_transfer/distance.json','../pace_transfer/zone.json','../pace_sources/wu.py',
           '../pace_blend/model.py','../graph_walker/pace.py','../graph_walker/dev.py',
           '../graph_walker/beam.py','../graph_walker/display.py','../graph_walker/follow.py',
           '../bearing_axis/walks.py','../bearing_axis/diagnose.py','../pace_transfer/check.py']
    return {n:stamp(HERE/n) for n in files}
