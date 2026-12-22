"""Paired validation of horizontal choice with and without the 2022 radio support."""
import json
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from .arbiter import options, infer, fuse, HERE
from .train import keys
from .run import (inputs,data18,files,slots,record,load_geo,checksum,ROOT,dump,
    evaluate,discordance,tables,verify)
from paired.xy_radio import survey,estimates,adjust,SET
from channel_floor.model import validation_obs,fit,predict
from paired.channel import confirm

@lru_cache(None)
def weights():
    with np.load(HERE/'rank.npz',allow_pickle=False) as f:return dict(f)

def paths(o,d,s,a,g,links):
    b,c,x=options(o,d,s,a,g,links)
    val=infer(x,weights())
    return dict(base=b,direct=c,mean=(b+c)*.5,trained=fuse(b,c,val))

def radio_paths(job,g,links,orig,p,obs):
    assert job[0]=='2022' and job[1]=='validation'
    _,o,d,s,a,_=record(job)
    t=d['t']
    # Exactly the same protected floor scheme as paired.assisted.
    res=paths(o,d,s,a,g,links)
    level=orig['base'][:,2]
    if not np.isfinite(o['p'][0]) and np.isfinite(p).any():
        if not np.isfinite(level).all():
            from floorflow.v3 import infer as floor
            level=floor({},o,s,g,a)
        level=confirm(level,g['levels'],p,.70,32)
        for q in res.values():
            keep=np.isfinite(q).all(axis=1)
            q[keep,2]=level[keep]
    mode=json.loads((ROOT/'paired/validation_xy_radio.json').read_text())['best']
    return {k:adjust(q,t,obs,*SET[mode]) for k,q in res.items()}

def one(task):
    job,support=task
    g,links,o,d,s,a=inputs(job)
    orig=paths(o,d,s,a,g,links)
    assisted=radio_paths(job,g,links,orig,*support) if support is not None else orig
    y=data18()[1][job[2]][1]['POSI'] if job[0]=='2018' else np.load(files(job)[1],allow_pickle=False)
    def grade(res):
        jump={k:int((np.linalg.norm(np.diff(q[:,:2],axis=0),axis=1)>3).sum()) for k,q in res.items()}
        score={k:evaluate(d['t'],q,y,g['origin']) for k,q in res.items()}
        return score,jump
    late=y[1:,0]-s[0]>60
    masks={'all':np.ones(len(late),bool),'later':late,'change':np.diff(y[:,3])!=0,
           'no_pressure':np.full(len(late),not np.isfinite(o['p'][0]))}
    return job[0],masks,grade(orig),grade(assisted)

def group(rows,idx):
    answer={}
    for label in rows[0][1]:
        score={k:np.vstack([r[idx][0][k][r[1][label]] for r in rows]) for k in rows[0][idx][0]}
        if not len(score['base']):continue
        answer[label]={k:dict(tables(v),**discordance(score['base'],v)) for k,v in score.items()}
        if label=='all':
            for k,q in answer[label].items():
                q['jumps_over_3m']=sum(r[idx][1][k] for r in rows)
    return answer

def fingerprint():
    assert keys()==json.loads((HERE/'fit_lock.json').read_text())
    return {n:checksum(ROOT/n) for n in ('heading_drift/compare.py','heading_drift/fit_lock.json',
        'heading_drift/fit.json','heading_drift/rank.npz','paired/channel.py','paired/xy_radio.py',
        'channel_floor/model.py','paired/validation_xy_radio.json')}

def main():
    verify(HERE/'validation_lock.json',fingerprint())
    clf=fit()
    loc=survey(load_geo('2022'))
    tasks=[(('2018','validation',i),None) for i in range(15)]
    for job in slots('validation'):
        if job[0]=='2022':
            obs=validation_obs(job[2])
            support=predict(clf,obs,record(job)[2]['t']),estimates(loc,obs)
        else:support=None
        tasks.append((job,support))
    with ProcessPoolExecutor(max_workers=3) as pool:rows=list(pool.map(one,tasks))
    assert len(rows)==63
    results={}
    prior=json.loads((HERE/'validation.json').read_text())
    for yr in ('2018','2019','2020','2022','2025','previous','radio2022','assisted'):
        idx=3 if yr in ('assisted','radio2022') else 2
        subset=[r for r in rows if (r[0]!='2018' if yr in ('previous','assisted')
                else r[0]==('2022' if yr=='radio2022' else yr))]
        res=group(subset,idx)
        results[yr]=res
        print(yr,[(k,v['pass5'],v['pass3'],v['jumps_over_3m'],v['p90_m']) for k,v in res['all'].items()],flush=True)
        if idx==2:
            for m in ('base','direct'):
                for k,v in res['all'][m].items():assert prior[yr]['all'][m][k]==v,(yr,m,k)
    ref=json.loads((ROOT/'paired/validation_assisted.json').read_text())['results']['all']
    for k,v in ref.items():assert results['assisted']['all']['base'][k]==v,k
    verify(HERE/'rank_validation.json',results)
if __name__=='__main__':main()
