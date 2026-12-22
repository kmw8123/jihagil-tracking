"""Secondary study after comparing the cluster options, identical display control per site."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from causal_audit.isolated import isolated
from .follow import (held,load,record,inertial,apply_guard,load_config,observations,models,
        likelihood,causal,jobs,dense,tracks,score,summarize,verify,HERE,ROOT,checksum)
from .glide import show


def one(job):
    d,pts,p=record(job)
    paths=tracks(d,{'prior':load(held(job))['baseline']})
    a=apply_guard(inertial(job,d),d['v'],*load_config())
    x,ok=observations(job,d['t'])['combined']
    cells,prob=likelihood(models(job[0])['align'],(causal(x,d['v'],'combined'),ok))
    q=dict(d,v=a)
    for name,c,m in [('grid',pts,p),('align',cells,prob)]:
        raw=isolated(q,c,m)
        loose,guard=dense(q,c,m)
        for method,z in [('isolated',raw),('open',loose),('guard',guard)]:
            for mode in ('cap','single','adaptive'):
                paths['_'.join([name,method,mode])]=show(q,z,mode)
    return score(job,d,paths)


def lock():
    return {n:checksum(ROOT/n) for n in ('route_vote/DISPLAY.md','route_vote/display.py',
        'route_vote/glide.py','route_vote/follow.json','route_vote/follow_lock.json')}


if __name__=='__main__':
    verify(HERE/'display_lock.json',lock())
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=[]
        for i,r in enumerate(pool.map(one,jobs())):
            rows.append(r)
            if i%15==0:print(i+1,flush=True)
    r=summarize(rows)
    s=r['scores']['all']
    ok=[k for k,v in r['motion'].items() if k!='prior' and v['ratio']<=1.25
        and v['reverse_pct']<=2. and s[k]['jumps_over_3m']==0]
    r['selected']=max(ok,key=lambda k:(s[k]['pass5'],s[k]['pass3'],-s[k]['p90_m']),default=None)
    print('selected',r['selected'])
    verify(HERE/'display.json',r)
