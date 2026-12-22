"""Learn an integral velocity residual from measured training chords only."""
import json
from pathlib import Path
import numpy as np
from tracking.source import ROOT,LOCAL
from motion_bank.prepare import YEARS,N,VAL,verify,checksum,load,motion_file,train_fixes,xy
from signal_match.gate import folds
from signal_match.train import source
from tracking.motion import encode,predict
from floor_integral.run import speed
from .model import input_rows,rescale


HERE=Path(__file__).resolve().parent
WIDTHS=(2,4,12)


def observations(job,d):
    yr,part,i=job
    if part not in ('train','validation') or yr not in YEARS or not 0<=i<(N if part=='train' else VAL)[yr]:
        raise ValueError('Development only')
    if yr=='2018':
        with np.load(source(job),allow_pickle=False) as f:r={k:f[k] for k in ('ACCE','GYRO','PRES','GNSS')}
        o=encode(r,d['start'][0])
    else:
        o=load(LOCAL/yr/'features'/f'{part}-{i:03}.npz')
    np.testing.assert_array_equal(o['t'],d['t'])
    np.testing.assert_allclose(.5*predict(o,speed()),abs(d['v']),rtol=1.e-7,atol=1.e-8)
    return o


def chords(d,y):
    j=d['t'].searchsorted(y[:,0],side='right')
    loc=xy(y,d['origin'])
    truth=np.diff(loc[:,0]+1j*loc[:,1])
    return j,truth,np.diff(y[:,0]),np.diff(y[:,3])


def integrate(v,j):
    return np.diff(np.cumsum(np.concatenate([np.zeros_like(v[:1]),v]),axis=0)[j],axis=0)


def rows(yr):
    marks=list(train_fixes(yr))
    fold=folds(marks)
    for i,y in enumerate(marks):
        d=load(motion_file(yr,i))
        o=observations((yr,'train',i),d)
        x=input_rows(o,d['v'])
        j,truth,dt,change=chords(d,y)
        raw=integrate(d['v'],j)
        xsum=integrate(x*d['v'][:,None],j)
        n=integrate(o['valid'].astype(float),j)
        use=(dt>=2)&(dt<=120)&(n>=1.8*dt)&(abs(truth)<=3.8*dt)
        if use.any():
            yield (xsum[use],raw[use],truth[use],dt[use],change[use],
                   np.full(int(use.sum()),fold[i],int))


def fit(rows,width):
    x,raw,truth,dt,change,_=rows
    x=x[:,:width]
    unit=raw/np.maximum(.01,abs(raw))
    # Under a small change the magnitude responds to the projection on the
    # current displacement. Optimize that alongside the absolute east/north error.
    a=np.vstack([(x*unit.conj()[:,None]).real,x.real,x.imag])
    b=np.r_[abs(truth)-abs(raw),(truth-raw).real,(truth-raw).imag]
    scale=np.maximum(5.,dt)
    a/=np.tile(scale,3)[:,None]
    b/=np.tile(scale,3)
    w=np.tile(np.where(change==0,1.,4.),3)*np.repeat([1.,.25,.25],len(dt))
    beta=np.zeros(width)
    for _ in range(15):
        c=w/np.sqrt(1.+((a@beta-b)/.12)**2)
        beta=np.linalg.solve(a.T@(c[:,None]*a)+np.eye(width)*.12,a.T@(c*b))
    return beta


def stats(v,truth):
    diff=abs(v)-abs(truth)
    e=abs(v-truth)
    if not len(e):return dict(count=0)
    return dict(count=len(e),vector_mae=round(float(e.mean()),4),
                chord_mae=round(float(abs(diff).mean()),4),bias=round(float(diff.mean()),4),
                within5=int((e<=5.).sum()))


def signature():
    return {p:checksum(ROOT/p) for p in ('vertical_stride/PLAN.md','vertical_stride/model.py',
       'vertical_stride/fit.py','floorflow/teacher_v3.json','models/ipin2025/speed.npz',
       'signal_match/motion.py','tracking/motion.py','signal_match/gate.py')}


def main():
    verify(HERE/'training_lock.json',signature())
    samples=[]
    sets={}
    for yr in YEARS:
        items=list(rows(yr))
        samples.extend(items)
        sets[yr]=dict(traces=N[yr],contributing=len(items),intervals=sum(len(z[1]) for z in items),
                      change=sum(int((z[4]!=0).sum()) for z in items))
        print(yr,sets[yr],flush=True)
    data=tuple(np.concatenate(x) for x in zip(*samples))
    x,raw,truth,dt,change,k=data
    scores={}
    for width in (0,*WIDTHS):
        p=raw.copy()
        for fold in range(4):
            if width:
                beta=fit(tuple(z[k!=fold] for z in data),width)
                p[k==fold]+=x[k==fold,:width]@beta
        err=abs(p-truth)+abs(abs(p)-abs(truth))
        loss=.75*err[change!=0].mean()+.25*err[change==0].mean()
        scores[str(width)]=dict(loss=round(float(loss),6),changed=stats(p[change!=0],truth[change!=0]),
                                flat=stats(p[change==0],truth[change==0]))
    best=min(WIDTHS,key=lambda n:scores[str(n)]['loss'])
    beta=fit(data,best)
    report=dict(sites=sets,training_cv_unclipped=scores,width=best,coefficients=beta.tolist())
    verify(HERE/'training.json',report)
    print(report['training_cv_unclipped'],best,flush=True)


if __name__=='__main__':main()
