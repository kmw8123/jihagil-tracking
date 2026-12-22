"""Replay real streams; no reference positions beyond the start are read here."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from .live import Live
from .predict import jobs,cache,output,MODES,HERE,ROOT,load,checksum,verify,weights,samples
from .validate import trial
from .compare import path as secondary


def probe(job,mode,expanded=False,policy='blended'):
    atlas,net=weights(job[0])
    d=load(cache(job,mode))
    n=min(240,len(d['t']))
    obs=samples(job,d['t'][:n],d['start'][0],atlas,mode)
    if expanded:
        beta=np.array(json.loads((ROOT/'heading_support/training.json').read_text('utf8'))['beta'])
        net=load(HERE/'supplement.npz')
        source=load(secondary(job,mode))
        weight=source['a']
        tag='alternative'
        key='extra_'+policy
    else:
        beta=None
        source=load(output(job,mode))
        weight=source['w']
        key=policy
        tag='screen'
    live=Live(d['start'][0],d['ref'].item(),bool(d['pressure']),d['pts'],atlas,net,policy,beta)
    views=[];seen=[]
    for i in range(n):
        views.append(live.step(d['t'][i],d['prior'][i],d['active'][i],d['z'][i],d['p'][i],
                d['take'][i],d['radio'][i],obs['packet'][i],obs['field'][i],obs['mag'][i]))
        seen.append(live.weight.copy())
    expected=load(trial(job,mode,tag))[key][:n]
    e=np.nanmax(abs(np.asarray(views)-expected))
    diff=abs(np.asarray(seen)-weight[:n]).max()
    np.testing.assert_allclose(views,expected,rtol=0.,atol=.001,err_msg=str((job,mode,expanded)))
    return n,e,diff


def one(job):
    return {k:probe(job,k) for k in MODES}


def summarize(rows):
    r={}
    for mode in MODES:
        n,e,d=zip(*(q[mode] for q in rows))
        r[mode]=dict(walks=len(n),ticks=sum(n),max_m=round(float(max(e)),8),max_weight=round(float(max(d)),8))
    return r


def lock():
    return {k:checksum(ROOT/k) for k in ('route_lattice/live.py','route_lattice/stream.py',
             'route_lattice/validation_lock.json','route_lattice/validation.json','heading_support/stream.py')}


if __name__=='__main__':
    verify(HERE/'stream_lock.json',lock())
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(one,[j for j in jobs() if j[2]==0]))
    r=summarize(rows)
    print(r)
    verify(HERE/'stream.json',r)
