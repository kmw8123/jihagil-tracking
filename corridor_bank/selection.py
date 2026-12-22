"""Diagnose failures at the support gate, the raw target, the speed cap and the screen."""
import json
import numpy as np
from route_vote.audit import clock,source,display,smooth
from .validate import jobs,HERE,ROOT,map_index,load,local,verify,checksum,run
from .hypotheses import collect
from .network import infer
from .predict import proposal,fuse
from concurrent.futures import ProcessPoolExecutor


def one(job):
    d=load(local(job))
    r=load(local(job,'refine'))
    d=dict(d,**{k:r[k] for k in ('p','active','take','z')})
    h,_,_=run(d,map_index(job[0]))
    net=load(HERE/'model.npz')
    a,b,c=proposal(d,net)
    raw=fuse(r['z'],h,a,b,c)
    target=raw['supported']
    use=(abs(a-r['z'])>6.)&(abs(a-h)<4.)&(c>.55)
    np.testing.assert_allclose(target,np.where(use,a,raw['mapped']))
    q=dict(d,v=d['active'])
    internal=display(q,target,True)
    output=smooth(q,internal)
    np.testing.assert_allclose(output,r['combined'],atol=1.e-6,rtol=0.)
    with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
    i,t=clock(d,y)
    floor=output[i,2]==y[1:,3]
    def ok(x):return abs(x[i]-t)<=5.
    def xy(arr):return arr[:,0]+1j*arr[:,1]
    avail=[]
    majority=[]
    offset=0
    for j,(z,mask,x) in collect(dict(d,v=d['delta']),d['pts'],d['p'],i):
        near=abs(z-t[offset:offset+len(j),None])<=5.
        offset+=len(j)
        avail.extend((near&mask).any(1))
        majority.extend((infer(x,mask,net)*near).sum(1)>=.5)
    allowed=c[i]>0.
    screen=ok(xy(output))
    base=ok(xy(r['prior']))
    out=dict(all=floor,failed=floor&~screen,recovered=floor&screen&~base,
             regressed=floor&~screen&base,preserved=floor&screen&base)
    stages=dict(eligible=allowed,backup=d['take'][i],eligible_and_near=allowed&avail,
                eligible_majority=allowed&majority,eligible_choice_close=allowed&ok(a),
                replaced=use[i],replaced_close=use[i]&ok(a),base_close=ok(r['z']),bank_close=ok(h),
                mapped_close=ok(raw['mapped']),target_close=ok(target),internal_close=ok(xy(internal)),
                screen_close=screen,internal_lost=ok(target)&~ok(xy(internal)),
                smooth_lost=ok(xy(internal))&~screen,none_close=~ok(target)&~ok(xy(internal))&~screen)
    return {k:dict(n=int(m.sum()),**{n:int((m&v).sum()) for n,v in stages.items()}) for k,m in out.items()}


def lock():
    return {k:checksum(ROOT/k) for k in ('corridor_bank/selection.py','corridor_bank/combined.json',
            'corridor_bank/diagnostic.json','walking_signal/local.py','heading_drift/stable.py',
            'walking_signal/screen.py')}


if __name__=='__main__':
    verify(HERE/'selection_lock.json',lock())
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(one,jobs()))
    result={k:{m:sum(r[k][m] for r in rows) for m in rows[0][k]} for k in rows[0]}
    verify(HERE/'selection.json',result)
    print(result['failed'],result['regressed'],flush=True)
