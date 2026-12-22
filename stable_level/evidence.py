"""Compute time-aligned causal evidence from existing development sensors only."""
import numpy as np
from functools import lru_cache
from level_evidence.model import evidence,predict,admissible
from level_evidence.validate import configure
from level_evidence.phase import pending
from level_evidence.timing import counts,update
from slot_signal.validate import observations,inertial
from signal_path.prepare import signals,jobs
from signal_match.train import source

@lru_cache(None)
def config():
    key,models=configure()
    if key!='motion':raise ValueError('Unexpected evidence')
    return {key:models[key]}


def field(level,pts,p):
    all_levels=np.unique(pts[:,2])
    masses=np.column_stack([p[:,pts[:,2]==f].sum(1) for f in all_levels])
    if not np.array_equal(all_levels,[0.,1.,2.]):raise ValueError('Only registered three-level survey')
    return masses


def evidence_rows(job,d):
    if job not in jobs() or job[0]!='2022' or bool(d['pressure']):raise ValueError('Unsupported')
    x=observations(job,d['t'])['combined'][0]
    o=inertial(job,d)
    level=d['prior'][:,2]
    X,p,valid=evidence(o,level,x)
    prob=predict(X['motion'],config()['motion'][0])
    candidate,reliability=admissible(level,p,valid,prob)
    early=update(job[0],False,level,o,x,config())['motion']
    mass=field(level,d['pts'],d['p'])
    return dict(level=level,mass=mass,valid=valid,early=early,count=counts(p,valid,level),
                pending=pending(p,valid,level),motion=p,prob=prob,velocity=abs(d['delta']),
                inferred=candidate)


def records():
    for job in jobs():
        if job[0]!='2022':continue
        d=signals(job)
        if bool(d['pressure']):continue
        yield job,d,evidence_rows(job,d)


def overview():
    seen=[]
    for job,d,row in records():
        with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
        j=d['t'].searchsorted(y[1:,0],side='right')-1
        for i,t in zip(j,y[1:,3].astype(int)):
            lvl=int(row['level'][i])
            if lvl==t:continue
            window=slice(max(0,i-7),i+1)
            e=row['early'][i]
            m=row['mass'][window].mean(0)
            seen.append([e==t,row['pending'][i]==np.sign(t-lvl),row['count'][i],
                      row['inferred'][i]==np.sign(t-lvl),m[t],m[lvl],
                      row['prob'][i,int(1+np.sign(t-lvl))],row['velocity'][window].mean()])
    a=np.asarray(seen)
    for label,sel in [('all',np.ones(len(a),bool)),('early',a[:,0]==1),('later',a[:,0]!=1)]:
        print(label,sel.sum(),np.round(a[sel].mean(0),3),flush=True)
        print('target leads',np.sum(a[sel,4]>a[sel,5]),'pending',np.sum(a[sel,1]))


if __name__=='__main__':overview()
