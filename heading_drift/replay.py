from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from .compare import (fit,survey,validation_obs,load_geo,predict,estimates,slots,record,
                     paths,radio_paths,inputs,data18,files,evaluate,group,verify,HERE,checksum,fingerprint)
from .stable import trials

def one(task):
    job,support=task
    g,links,o,d,s,a=inputs(job)
    orig=paths(o,d,s,a,g,links)
    alt=radio_paths(job,g,links,orig,*support) if support is not None else orig
    first=trials(orig['trained'],o,d,s,a)
    second=trials(alt['trained'],o,d,s,a) if support is not None else first
    y=data18()[1][job[2]][1]['POSI'] if job[0]=='2018' else np.load(files(job)[1],allow_pickle=False)
    def grade(res):
        jump={k:int((np.linalg.norm(np.diff(q[:,:2],axis=0),axis=1)>3).sum()) for k,q in res.items()}
        score={k:evaluate(d['t'],q,y,g['origin']) for k,q in res.items()}
        return score,jump
    late=y[1:,0]-s[0]>60
    masks={'all':np.ones(len(late),bool),'later':late,'change':np.diff(y[:,3])!=0,
           'no_pressure':np.full(len(late),not np.isfinite(o['p'][0]))}
    def prepare(q):return grade(dict(q,base=q['raw']))
    return job[0],masks,prepare(first),prepare(second)

def manifest():
    verify(HERE/'validation_lock.json',fingerprint())
    return {n:checksum(HERE/n) for n in ('STABLE.md','stable.py','replay.py','validation_lock.json',
                                         'rank_validation.json')}

if __name__=='__main__':
    verify(HERE/'stable_lock.json',manifest())
    classifier=fit()
    loc=survey(load_geo('2022'))
    tasks=[(('2018','validation',i),None) for i in range(15)]
    for job in slots('validation'):
        support=None
        if job[0]=='2022':
            obs=validation_obs(job[2])
            support=predict(classifier,obs,record(job)[2]['t']),estimates(loc,obs)
        tasks.append((job,support))
    with ProcessPoolExecutor(max_workers=3) as pool:rows=list(pool.map(one,tasks))
    reference=json.loads((HERE/'rank_validation.json').read_text())
    results={}
    for yr in reference:
        idx=3 if yr in ('assisted','radio2022') else 2
        subset=[r for r in rows if (r[0]!='2018' if yr in ('previous','assisted')
                else r[0]==('2022' if yr=='radio2022' else yr))]
        res=group(subset,idx)
        for label,items in res.items():
            items.pop('base')
            for k,v in items['raw'].items():
                if not k.endswith(('_loss','_gain')):assert v==reference[yr][label]['trained'][k]
        results[yr]=res
        print(yr,[(k,v['pass5'],v['pass3'],v['jumps_over_3m'],v['p90_m']) for k,v in res['all'].items()],flush=True)
    verify(HERE/'stable_validation.json',results)
