"""Propagate heading-adjusted measurements and score alternative training objectives."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from heading_support.model import evidence,adjust
from .predict import (jobs,cache,output,MODES,HERE,ROOT,save,load,checksum,verify,
          weights,samples,context,encode,extract,infer,BEAMS)
from .bank import proposals
from .validate import evaluate,summarize,trial


def velocity(d):
    beta=np.array(json.loads((ROOT/'heading_support/training.json').read_text('utf8'))['beta'])
    level=np.where(np.isfinite(d['prior']).all(1),d['prior'][:,2],np.nan)
    x=evidence(d['pts'],d['p'],level,d['active'],d['take'])
    return adjust(d['active'],x,beta)['yaw']


def path(job,mode):
    p=output(job,mode)
    return p.with_name(p.stem+'-yaw.npz')


def infer_pair(d,obs,atlas,main,second):
    wifi,ready=encode(obs['packet'])
    s=context(d['prior'],d['active'],d['pts'],d['p'],dict(obs,wifi=wifi,radio=ready),atlas)
    valid=s['ok']&~d['take']
    index=np.flatnonzero(valid)
    z=np.zeros((len(valid),BEAMS),complex)
    w=np.zeros(z.shape,'f4')
    a=np.zeros_like(w)
    for j in range(0,len(index),96):
        i=index[j:j+96]
        y,m,x=extract(s,atlas,i)
        z[i]=y
        w[i]=infer(x,m,main)
        a[i]=infer(x,m,second)
    return dict(z=z,w=w,a=a)


def targets(d,q):
    out={}
    for key,w in [('heading',q['w']),('extra',q['a'])]:
        parts=proposals(d,dict(z=q['z'],w=w))
        for kind in ('near','redirect','blended'):
            out[key+'_'+kind]=parts[kind]
    return out


def one(job):
    atlas,main=weights(job[0])
    second=load(HERE/'supplement.npz')
    out={}
    for mode in MODES:
        d=load(cache(job,mode))
        d['active']=velocity(d)
        obs=samples(job,d['t'],d['start'][0],atlas,mode)
        q=infer_pair(d,obs,atlas,main,second)
        save(path(job,mode),**q,active=d['active'])
        out[mode]=evaluate(job,mode,d,dict(yaw=d['z'],**targets(d,q)),'alternative')
    return out


def lock():
    return {k:checksum(ROOT/k) for k in ('route_lattice/compare.py','route_lattice/predict.py',
        'route_lattice/validate.py','route_lattice/model.npz','route_lattice/supplement.npz',
        'route_lattice/supplement_lock.json','route_lattice/bank.py','route_lattice/supplement.json',
        'heading_support/model.py','heading_support/training.json','route_lattice/COMPARE.md')}


if __name__=='__main__':
    verify(HERE/'compare_lock.json',lock())
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=[]
        for j,r in enumerate(pool.map(one,jobs())):
            if j%12==0:print(j+1,flush=True)
            rows.append(r)
    verify(HERE/'compare.json',summarize(rows))
