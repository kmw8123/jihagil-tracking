"""Replay the full tracks before opening marker times. Report both tracking and reversals."""
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from signal_match.baseline import path
from signal_match.train import source
from signal_match.align import likelihood
from motion_bank.validate import grade,collect,mode,NAMES,cache,success
from motion_bank.display import movement
from motion_bank.compare import pair
from transfer_audit.audit import movement as interior, radius_check
from .local import local,merge,display
from .fit import (HERE,ROOT,YEARS,VAL,PRIVATE,CONFIG,observations,causal,file,
                  checksum,verify,save,signature,load,xy)


@lru_cache(None)
def asset(yr,key):
    path=PRIVATE.parent/'walking_signal01'/yr/(key+'.npz')
    return load(file(yr,key)),load(path)['points']


def predfile(job):
    cache(*job)
    yr,part,i=job
    if part!='validation':raise ValueError('Only validation')
    return PRIVATE.parent/'walking_signal01'/yr/f'validation-{i:03}.npz'


def prepare(job):
    yr=job[0]
    data=load(path(job))
    orig=load(cache(*job))
    obs=observations(job,data['t'])
    raw={}
    outputs={}
    for k in CONFIG:
        key='field' if k=='field' else 'combined'
        d=mode(data,key)
        x,ok=obs[key]
        cells,p=likelihood(asset(yr,k),(causal(x,d['v'],k),ok))
        raw[k]=p
        old=orig[key+'_pts'],orig[key+'_prob']
        new=cells,p
        mix=merge(old,new)
        if key not in outputs:
            z=local(d,*old)
            np.testing.assert_allclose(z,orig[key+'_z'][:,NAMES.index('local')],atol=1.e-6,rtol=0.)
            outputs[key]=dict(prior=display(d,z,False),momentum=display(d,z,True))
        for case,parts in [('new',new),('mix',mix)]:
            z=local(d,*parts)
            tag=case if k!='static' else 'static_'+case
            outputs[key][tag]=display(d,z,False)
            outputs[key][tag+'_momentum']=display(d,z,True)
    save(predfile(job),**raw)
    return data,outputs


def score(job,d,preds):
    with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
    t,v=d['t'],d['v']
    return (grade(job,d,preds),{k:movement(z,d) for k,z in preds.items()},
            interior(t,v,preds,y[:,0]),radius_check(t,y[:,0],xy(y,d['origin']),preds))


def one(job):
    data,pred=prepare(job)
    return {k:score(job,data,p) for k,p in pred.items()}


def package(rows):
    stats=collect([r[0] for r in rows])
    inner=sum((r[2] for r in rows),Counter())
    bad=sum((r[3] for r in rows),Counter())
    ratios={}
    matches={}
    def good(k):
        return np.concatenate([success(r[0][2][k]) for r in rows])
    for k in stats['all']['all']:
        n,total,walk,cap,jump=sum(r[1][k] for r in rows)
        if jump:raise ValueError('Excessive correction')
        ratios[k]=dict(ratio=round(float(total/walk),4),cap_pct=round(100*float(cap/n),2),
            pairs=inner[k+'_large_pairs'],reversals=inner[k+'_reversals'],
            reverse_pct=round(100.*inner[k+'_reversals']/max(1,inner[k+'_large_pairs']),2),
            incompatible=bad[k+'_ticks'])
        matches[k]=pair(good('prior'),good(k))
    return dict(scores={k:d['all'] for k,d in stats.items()},
                by_group={k:v for k,v in stats['all'].items() if isinstance(v,dict) and k!='all'},
                interior_steps=inner['steps'],radius_checks=bad['points'],motion=ratios,paired=matches)


def lock():
    return {k:checksum(ROOT/k) for k in ('walking_signal/train_lock.json','walking_signal/training.json',
        'walking_signal/local.py','walking_signal/validate.py','transfer_audit/audit.py',
        'signal_match/align.py','motion_bank/validate.py','motion_bank/display.py')}


def main():
    verify(HERE/'train_lock.json',signature())
    verify(HERE/'validation_lock.json',lock())
    jobs=[(yr,'validation',i) for yr in YEARS for i in range(VAL[yr])]
    rows=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i,h in enumerate(pool.map(one,jobs)):
            rows.append(h)
            if i%15==0:print(i+1,flush=True)
    for key in rows[0]:
        r=package([row[key] for row in rows])
        ref=json.loads((ROOT/f'motion_bank/display_{key}.json').read_text('utf8'))
        for yr in ('all','previous',*YEARS):
            for what in ('pass5','pass3','median_m','p90_m','floor_count'):
                assert r['scores'][yr]['prior'][what]==ref[yr]['all']['capped'][what]
        for k,v in r['scores']['all'].items():
            print(key,k,v['pass5'],v['pass3'],v['p90_m'],r['motion'][k]['ratio'],r['motion'][k]['reverse_pct'])
        verify(HERE/(key+'.json'),r)


if __name__=='__main__':main()
