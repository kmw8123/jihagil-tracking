"""A fixed two-by-two comparison on the same timestamps. No fitting in this module."""
import json,sys
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import numpy as np
from .cache import slots,record,load_geo,HERE,ROOT,dump,checksum
from .bridge import locate
from .landings import connections
from .score import groups,collect
from .compare import xy_options,lock
from floorflow.v3 import infer
from multifloor_heading.track import locate as original

def fingerprint():
    index=lock()
    manifest=json.loads((ROOT/'floorflow'/'lock_v3.json').read_text())
    for name,sha in manifest.items():
        p=(ROOT/'floorflow'/name).resolve()
        assert checksum(p)==sha, name
        index[p.relative_to(ROOT).as_posix()]=sha
    for name in ('paired/revision.py','paired/PROTOCOL_v3.md','paired/validation_v3.json',
                 'tracking/motion.py','tracking/evaluate.py','recovery/beam.py'):
        index[name]=checksum(ROOT/name)
    return index

def variants(job,x):
    r,o,d,s,a,b=x
    g=load_geo(job[0])
    links=connections(job[0])
    f=infer(r,o,s,g,a)
    assert len(f)==len(b)
    if np.isfinite(o['p'][0]):assert np.array_equal(f,d['floor'])
    state={**d,'floor':f}
    xy=locate(d,g,links,s[3],**xy_options())[0]
    if np.array_equal(f,d['floor']):
        floor=b
        combined=xy
    else:
        floor=original(state,g,conf=.4,learned=False)
        combined=locate(state,g,links,s[3],**xy_options())[0]
    return dict(base=b,xy=xy,floor=floor,combined=combined)

def discordance(e,f):
    def masks(data):
        close=data[:,0]<=5
        right=data[:,1]==1
        return dict(floor=right,xy=close,joint=close&right)
    old=masks(e)
    new=masks(f)
    return {name+'_'+label:int(np.sum(m)) for name in old
        for label,m in [('gain',~old[name]&new[name]),('loss',old[name]&~new[name])]}

def worker(job):
    x=record(job)
    paths=variants(job,x)
    chunk=list(groups(job,x,paths))
    full={name:e for name,key,e in chunk if key=='all'}
    return chunk,{key:discordance(full['base'],v) for key,v in full.items() if key!='base'}

def run(part):
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(worker,slots(part)))
    result=collect(chunk for chunk,_ in rows)
    assert result['base']==json.loads((HERE/(part+'_baseline.json')).read_text())
    delta={}
    for key in ('xy','floor','combined'):
        c=Counter()
        for _,row in rows:c.update(row[key])
        delta[key]=dict(c)
    for k,d in result.items():
        print(part,k, [(n,d[n]['floor_count'],d[n]['pass5']) for n in ('all','change','no_pressure')],delta.get(k,{}))
    target=HERE/(part+'_v3.json')
    info=dict(results=result,delta=delta)
    if target.exists():
        if json.loads(target.read_text())!=info:raise ValueError('Results changed')
    else:dump(target,info)

if __name__=='__main__':
    cmd=sys.argv[1]
    path=HERE/'lock_v3.json'
    if cmd=='freeze':
        if path.exists():raise ValueError('Frozen')
        dump(path,fingerprint())
    elif cmd=='test':
        if json.loads(path.read_text())!=fingerprint():raise ValueError('Frozen inputs changed')
        run(cmd)
    elif cmd=='validation':run(cmd)
    else:raise ValueError(cmd)
