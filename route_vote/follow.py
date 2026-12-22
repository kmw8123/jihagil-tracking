"""Apply the old and new grids with unchanged input features and the same display."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from causal_audit.isolated import isolated
from vertical_stride.stream import load_config
from vertical_stride.fit import observations as inertial
from vertical_stride.guard import apply_guard
from survey_align.validate import models,likelihood,observations,causal
from .dense import dense
from .validate import held,record,load,jobs,tracks,score,summarize,verify,HERE,ROOT,checksum


def one(job):
    d,pts,p=record(job)
    base=load(held(job))
    paths=tracks(d,{'prior':base['baseline'],'fixed':base['candidates'][:,4],
                    'near':base['candidates'][:,5]})
    a=apply_guard(inertial(job,d),d['v'],*load_config())
    x,ok=observations(job,d['t'])['combined']
    cells,prob=likelihood(models(job[0])['align'],(causal(x,d['v'],'combined'),ok))
    for tag,v in [('',d['v']),('step_',a)]:
        q=dict(d,v=v)
        raw={}
        for name,c,m in [('grid',pts,p),('align',cells,prob)]:
            if tag or name=='align':raw[tag+name]=isolated(q,c,m)
            y,z=dense(q,c,m)
            raw[tag+name+'_open']=y
            raw[tag+name+'_guard']=z
        paths.update(tracks(q,raw))
    return score(job,d,paths)


def lock():
    return {n:checksum(ROOT/n) for n in ('route_vote/FOLLOW.md','route_vote/follow.py',
      'route_vote/dense.py','route_vote/model.py','route_vote/audit.py','route_vote/validation.json',
      'survey_align/validation.json','survey_align/training.json','vertical_stride/guard.json',
      'vertical_stride/training.json','vertical_stride/guard.py','causal_audit/isolated.py')}


if __name__=='__main__':
    verify(HERE/'follow_lock.json',lock())
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=[]
        for i,r in enumerate(pool.map(one,jobs())):
            rows.append(r)
            if i%10==0:print('track',i+1,flush=True)
    verify(HERE/'follow.json',summarize(rows))
