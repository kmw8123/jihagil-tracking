"""Keep the original per-observation classifier, the XY-only variant and the full pipeline separate."""
import json,sys
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from functools import lru_cache
import numpy as np
from .cache import slots,files,record,load_geo,HERE,ROOT,dump,checksum
from .bridge import locate
from .landings import connections,correction
from .score import groups,collect
from floorflow.model import infer
from multifloor_heading.track import locate as original

@lru_cache(None)
def xy_options():
    spec=json.loads((HERE/'validation_xy.json').read_text('utf8'))
    return spec['settings'][spec['selected']]

def compatible(level,base,links,limit,levels):
    # The inertial floor proposal is an event, not a repeated request for a new floor.
    last=level[0]
    out=np.full_like(level,last)
    z=base[:,0]+1j*base[:,1]
    j=0
    for i in np.flatnonzero(np.diff(level))+1:
        step=int(np.sign(level[i]-level[i-1]))
        k=int(np.searchsorted(levels,last))+step
        if 0<=k<len(levels) and np.isfinite(z[i]):
            target=levels[k]
            refs=links.get((last,target),[])
            if refs and correction(z,i,refs,limit) is not None:
                out[j:i]=last
                last=target
                j=i
    out[j:]=last
    return out

def variants(job,x,mode):
    r,o,d,s,a,b=x
    g=load_geo(job[0]);links=connections(job[0])
    base=b.copy()
    f=infer(r,o,s,g,a,base_xy=base)
    assert len(f)==len(b)
    options={'base':base}
    xy=locate(d,g,links,s[3],**xy_options())[0]
    options['xy']=xy
    pressure=np.isfinite(o['p'][0])
    if pressure:assert np.array_equal(f,d['floor'])
    choices={'learned':f}
    for radius in (12,24):
        choices['context'+str(radius)]=f if pressure else compatible(f,base,links,radius,g['levels'])
    if mode is not None:choices={mode:choices[mode] if mode!='base' else d['floor']}
    seen={}
    for k,fl in choices.items():
        key=fl.tobytes()
        if key in seen:
            item=seen[key]
        elif np.array_equal(fl,d['floor']):
            item=(base,xy)
        else:
            state={**d,'floor':fl}
            item=(original(state,g,conf=.4,learned=False),locate(state,g,links,s[3],**xy_options())[0])
        seen[key]=item
        options[k+'_floor'],options[k+'_combined']=item
    return options

def run_job(item):
    job,mode=item
    x=record(job)
    v=variants(job,x,mode)
    return list(groups(job,x,v))

def lock():
    paths=[HERE/(s+'.py') for s in ['cache','bridge','landings','compare','score','trial']]
    paths+=[ROOT/'floorflow'/p for p in ('model.py','trees.json','decision.json','train.py','validate.py')]
    paths+=[HERE/p for p in ('validation_xy.json','validation_joint.json','PLAN.md')]
    paths+=[ROOT/p for p in ['multifloor_heading/track.py','floors/linear_2022.json','models/ipin2025/speed.npz']]
    return {p.relative_to(ROOT).as_posix():checksum(p) for p in paths}

def run(part):
    mode=None
    if part=='test':
        if lock()!=json.loads((HERE/'lock.json').read_text()):raise ValueError('Frozen parameters changed')
        mode=json.loads((HERE/'validation_joint.json').read_text())['mode']
    with ProcessPoolExecutor(max_workers=4) as pool:
        result=collect(pool.map(run_job,[(job,mode) for job in slots(part)]))
    if part=='validation':
        score=lambda k:tuple(result[k][c][s] for c,s in [('all','floor_count'),('change','floor_count'),('all','pass5'),('all','pass3')])
        best=max(['xy','learned_combined','context12_combined','context24_combined'],key=score)
        mode=best.split('_')[0] if best!='xy' else 'base'
    assert result['base']==json.loads((HERE/(part+'_baseline.json')).read_text())
    for k,d in result.items():print(part,k,[(n,d[n]['floor_count'],d[n]['pass5']) for n in ('all','change','no_pressure')])
    target=HERE/(part+'_joint.json')
    info=dict(mode=mode,results=result)
    if target.exists():
        if json.loads(target.read_text())!=info:raise ValueError('Results changed')
    else:dump(target,info)
    print('selected',mode)
if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='freeze':
        if (HERE/'lock.json').exists():raise ValueError('Locked')
        dump(HERE/'lock.json',lock())
    elif cmd in ('validation','test'):run(cmd)
    else:raise ValueError(cmd)
