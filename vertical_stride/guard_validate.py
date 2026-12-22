"""Reuse the locked comparison for a training-selected continuity guard."""
import json
import numpy as np
from .validate import (dest,load,mode,local,asset,predfile,smooth,display,score,
                       HERE,ROOT,source,YEARS,VAL,observations,integrate,chords,
                       verify,checksum,signature,summarize,lock as validation_lock)
from .guard import apply_guard,lock as guard_lock


def predict(job,beta,cfg):
    src=load(dest(job))
    d=mode(src,'field')
    d['prior']=np.c_[src['plain'][:,:2],src['prior'][:,2]]
    o=observations(job,d)
    v=apply_guard(o,d['v'],beta,cfg)
    c=dict(d,v=v)
    model=asset(job[0],'combined')
    pts=model[1]
    p=load(predfile(job))['combined']
    result={}
    for name,m,a in [('prior',d,p),('guard',c,p)]:
        result[name]=smooth(m,display(m,local(m,pts,a),True))
    return result,d,v


def one(job,beta,cfg):
    states,d,v=predict(job,beta,cfg)
    with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
    j,target,dt,change=chords(d,y)
    old=integrate(d['v'],j)
    corrected=integrate(v,j)
    finite=np.isfinite(target)&(dt>0)
    if not finite.all():raise ValueError('Invalid reference')
    transfer=change!=0
    has=np.full(len(change),bool(d['pressure']))
    masks={'all':np.ones(len(change),bool),'flat':~transfer,'change':transfer,
           'up':change>0,'down':change<0,'change_pressure':transfer&has,
           'change_without_pressure':transfer&~has}
    items={key:(target[x],old[x],corrected[x]) for key,x in masks.items()}
    return score(job,d,states),items


def lock():
    return {p:checksum(ROOT/p) for p in ('vertical_stride/validation_lock.json',
        'vertical_stride/guard_lock.json','vertical_stride/guard.json','vertical_stride/guard_validate.py')}


def main():
    verify(HERE/'training_lock.json',signature())
    verify(HERE/'validation_lock.json',validation_lock())
    verify(HERE/'guard_lock.json',guard_lock())
    verify(HERE/'guard_validate_lock.json',lock())
    cfg={k:q['config'] for k,q in json.loads((HERE/'guard.json').read_text('utf8')).items()}
    beta=json.loads((HERE/'training.json').read_text('utf8'))['coefficients']
    rows=[]
    for yr in YEARS:
        for i in range(VAL[yr]):
            rows.append(one((yr,'validation',i),beta,cfg))
        print(yr,'records',len(rows),flush=True)
    res=summarize(rows)
    verify(HERE/'guard_validation.json',res)
    print('Raw displacement',res['displacements']['all']['change'])
    for n,k in res['scores']['all'].items():
        print(n,k['pass5'],k['pass3'],k['p90_m'],k['changes_joint'],res['motion'][n])


if __name__=='__main__':main()
