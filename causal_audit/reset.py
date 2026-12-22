"""Measure cross-floor seed and zero-weight seed influence without changing frozen models."""
import json
from pathlib import Path
import numpy as np
from .isolated import isolated
from walking_signal.view import (mode,local,score,load,dest,display,smooth,asset,predfile,
                                 package,YEARS,VAL,ROOT,verify,checksum)
HERE=Path(__file__).resolve().parent


def one(job):
    if job[1]!='validation':raise ValueError('Development only')
    data=load(dest(job))
    d=mode(data,'field')
    d['prior']=np.c_[data['plain'][:,:2],data['prior'][:,2]]
    p=load(predfile(job))['combined']
    pts=asset(job[0],'combined')[1]
    z=local(d,pts,p)
    np.testing.assert_allclose(z,isolated(d,pts,p,mask='baseline'),atol=1e-8,rtol=0.)
    def render(x):
        return smooth(d,display(d,x,True))
    states={'prior':render(z)}
    changes={}
    for key in ('reset','positive'):
        alt=isolated(d,pts,p,mask=key)
        states[key]=render(alt)
        step=np.linalg.norm(states[key][:,:2]-states['prior'][:,:2],axis=1)
        changes[key]=np.array([len(d['t']),(abs(alt-z)>1e-6).sum(),
            (step>1e-6).sum(),(step>1.).sum(),np.max(abs(alt-z)),np.nanmax(step)])
    return score(job,d,states),changes


def signature():
    return {p:checksum(ROOT/p) for p in ('causal_audit/isolated.py','causal_audit/reset.py',
            'walking_signal/factor.json','walking_signal/local.py')}


def main():
    jobs=[(yr,'validation',i) for yr in YEARS for i in range(VAL[yr])]
    rows=[]
    for i,j in enumerate(jobs):
        rows.append(one(j))
        if i%10==0:print(i+1,flush=True)
    result=package([r for r,_ in rows])
    ref=json.loads((ROOT/'walking_signal/factor.json').read_text('utf8'))
    for yr,group in result['scores'].items():
        for k in ('pass3','pass5','median_m','p90_m','floor_count','wrong_xy_only'):
            assert ref['scores'][yr]['floor_input'][k]==group['prior'][k]
    changes={}
    for key in ('reset','positive'):
        a=np.stack([r[key] for _,r in rows])
        n,changed,moved,over1=map(int,a[:,:4].sum(0))
        changes[key]=dict(ticks=n,raw_changed=changed,display_changed=moved,display_over_m=over1,
            traces_with_raw_changes=int((a[:,1]>0).sum()),max_raw_m=round(a[:,4].max().item(),5),
            max_display_m=round(a[:,5].max().item(),5))
    print(changes,result['paired'],flush=True)
    verify(HERE/'reset.json',dict(scores=result['scores'],changes=changes,paired=result['paired'],
        motion=result['motion'],hashes=signature()))


if __name__=='__main__':main()
