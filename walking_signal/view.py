"""Compare navigation display and internal positions over identical data and timing."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from .join import (HERE,ROOT,YEARS,VAL,checksum,verify,load,path,dest,cache,mode,local,score,
                   asset,predfile,display,package,paired,signature)
from .stream import Walker
from .validate import observations
from .screen import smooth


def one(job):
    base=mode(load(path(job)),'combined')
    d=mode(load(dest(job)),'combined')
    p=load(predfile(job))
    prev=load(cache(*job))
    paths={'prior':display(base,local(base,prev['combined_pts'],prev['combined_prob']),False)}
    a=asset(job[0],'combined')
    b=asset(job[0],'static')
    for tag,prob in [('learned',p['combined']),('average',.5*(p['combined']+p['static']))]:
        z=local(d,a[1],prob)
        out=display(d,z,True)
        paths[tag+'_walk']=out
        paths[tag+'_view']=smooth(d,out)
    meta={}
    if job[2]==0:
        walker=Walker(t0=d['start'][0],ref=d['ref'].item(),model=a,static=b)
        x,ok=observations(job,d['t'])['combined']
        n=min(400,len(x))
        r=np.stack([walker.step(d['t'][i],d['prior'][i],d['v'][i],x[i],ok[i])['walk']
                    for i in range(n)])
        np.testing.assert_allclose(r,paths['average_walk'][:n],atol=1.e-5,rtol=0.)
        meta=dict(ticks=n,max_delta=round(float(np.nanmax(abs(r-paths['average_walk'][:n]))),8))
    return score(job,d,paths),meta


def lock():
    return {k:checksum(ROOT/k) for k in ('walking_signal/SCREEN.md','walking_signal/view.py',
        'walking_signal/screen.py','walking_signal/online_check.json','walking_signal/join_combined.json')}


def main():
    verify(HERE/'join_lock.json',signature())
    verify(HERE/'view_lock.json',lock())
    jobs=[(yr,'validation',i) for yr in YEARS for i in range(VAL[yr])]
    with ProcessPoolExecutor(max_workers=2) as pool:results=list(pool.map(one,jobs))
    rows=[r for r,_ in results]
    summary=package(rows)
    summary['routes']=paired(rows)
    summary['stream']={r[0][0]:v for r,v in results if v}
    ref=json.loads((HERE/'join_combined.json').read_text('utf8'))
    for yr in summary['scores']:
        for k in ('prior','average_walk','learned_walk'):
            assert ref['scores'][yr][k]==summary['scores'][yr][k]
    for k,v in summary['scores']['all'].items():
        print(k,v['pass5'],v['pass3'],v['p90_m'],summary['motion'][k])
    verify(HERE/'view.json',summary)


if __name__=='__main__':main()
