"""Fusion of three simultaneous causal estimates, followed by one movement limiter."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from step_vector.run import (tasks,inputs,record,variants,vector,stable,correct,grade,
                collect,xy_options,feats,fuse,infer,weights,ROOT,checksum,verify)
from .run import paths,atlas,HERE
from .soft import locate

def centre(series):
    data=np.stack(series,axis=0)
    for q in data[1:]:
        if not np.array_equal(q[:,2],data[0,:,2],equal_nan=True):raise ValueError('floor mismatch')
    xy=data[:,:,:2]
    result=data[0].copy()
    mean=xy.mean(0)
    for _ in range(4):
        d=np.linalg.norm(xy-mean,axis=-1)
        w=3./np.maximum(3.,d)
        mean=(xy*w[:,:,None]).sum(0)/w.sum(0)[:,None]
    result[:,:2]=mean
    return result

def estimates(pair,g,links,s,route):
    a,b=pair
    ref=paths(pair,g,links,s,None,False)
    scored=paths(pair,g,links,s,route,False)
    steer=paths(pair,g,links,s,route,True)
    soft=[locate(p,g,links,s[3],atlas=route,**xy_options())[0] for p in pair]
    smooth=fuse(*soft,infer(feats(*soft,a,b,g),weights()))
    return dict(base=ref,fused=centre([ref,scored,steer]),tapered=smooth)

def one(task):
    job,support=task
    if job[1]!='validation':raise ValueError('only validation')
    g,links,o,d,s,a=inputs(job)
    direct=variants(o,d,a)[0]['direct']
    v=vector(direct)
    pair=(d,direct)
    route=atlas(job[0])
    original=estimates(pair,g,links,s,route)
    def shown(q):return stable(q,d['t'],s[0],d['ref'],v)
    plain={k:shown(p) for k,p in original.items()}
    plain.update(same_level=plain['base'],same_fused=plain['fused'])
    assisted=plain
    if support is not None:
        rawlevel=record(job)[2]['floor']
        aux=original
        if not np.array_equal(rawlevel,d['floor']):
            aux=estimates([dict(q,floor=rawlevel) for q in pair],g,links,s,route)
        aux=dict(aux,same_level=original['base'],same_fused=original['fused'])
        assisted={k:shown(correct(p,d,o,g,support)) for k,p in aux.items()}
    return grade(job,g,o,d,s,plain,assisted)

def lock():
    return {n:checksum(ROOT/n) for n in ('corridor_axis/consensus.py','corridor_axis/soft.py',
        'corridor_axis/CONSENSUS.md','corridor_axis/run.py','corridor_axis/lock.json',
        'corridor_axis/validation.json','step_vector/run.py','paired/xy_radio.py')}

if __name__=='__main__':
    verify(HERE/'fusion_lock.json',lock())
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=[]
        for i,q in enumerate(pool.map(one,tasks())):
            rows.append(q)
            if i%15==0:print('Processed',i+1,flush=True)
    results,_=collect(rows)
    for key in set(results)-{'assisted','radio2022'}:
        for group in results[key].values():
            assert group.pop('same_level')==group['base']
            assert group.pop('same_fused')==group['fused']
    verify(HERE/'fusion.json',results)
