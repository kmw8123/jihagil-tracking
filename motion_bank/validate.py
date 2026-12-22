"""Evaluate every validation fix. No scoring label or marker time in inference."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from signal_match import score
from signal_match.followup import streak
from signal_match.confidence import alternatives
from signal_match.align import likelihood
from signal_match.baseline import path
from signal_match.train import source
from signal_match.score import grade,success,collect
from .prepare import (YEARS,MODES,VAL,HERE,ROOT,geo,observations,cache,save,load,
                      verify,checksum,xy)
from .train import signature as train_sig
from .model import atlas,candidates,learn_scores,choose,shown,NAMES


def replay(d,pts,p,index,m):
    z,x = candidates(d,pts,p,index)
    q = learn_scores(x,m)
    outputs = choose(z,q)
    tracks = {k:shown(d,v) for k,v in outputs.items()}
    return tracks,z,q


def mode(d,key):
    base = d['prior'] if key=='combined' else d['plain']
    return dict(prior=base,v=d['v'],start=d['start'],origin=d['origin'],ref=d['ref'],
                pressure=d['pressure'],t=d['t'])


def validation(yr):
    models = score.load(yr)
    index = atlas(geo(yr)[0])
    gate = load(ROOT/'signal_match/gate.npz')
    rank = load(HERE/'rank.npz')
    out = []
    for i in range(VAL[yr]):
        job = yr,'validation',i
        d = load(path(job))
        feat = observations(job,d['t'])
        record = {}
        for key in MODES:
            r = mode(d,key)
            pts,p = likelihood(models[key],feat[key])
            old = alternatives(r,pts,p,gate)
            tracks,z,q = replay(r,pts,p,index,rank)
            tracks.update(prior=r['prior'],greedy=old['greedy'],blend=old['blend'])
            private = dict(pts=pts,prob=p,z=z,rank=q,**tracks)
            record.update({key+'_'+k:v for k,v in private.items()})
        save(cache(*job),**record)
        out.append(report(job,d,record))
    print(yr,'done',flush=True)
    return out


def report(job,d,record):
    with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
    j = d['t'].searchsorted(y[1:,0],side='right')-1
    good = (j>=0)&(y[1:,0]-d['t'][j]<=.501)
    pos = xy(y[1:],d['origin'])
    true = pos[:,0]+1j*pos[:,1]
    out = {}
    for key in MODES:
        vals = {n[len(key)+1:]:v for n,v in record.items() if n.startswith(key+'_')}
        paths = {k:vals[k] for k in ('prior','greedy','blend','best','cluster')}
        result = grade(job,d,paths)
        # Offline diagnostic only. No limits or success rates derived from this
        # oracle are used for deployment or as a prediction.
        err = abs(vals['z'][j]-true[:,None])
        same = good&(paths['prior'][j,2]==y[1:,3])
        covers = same[:,None] & (err<=5.)
        out[key] = result,y[1:,0],covers
    return out


def package(data,key):
    available = [row[key] for row in data]
    rows = [r for r,t,c in available]
    stats = collect(rows)
    f = 'followup' if key=='combined' else 'without'
    ref = json.loads((ROOT/f'signal_match/{f}.json').read_text())
    diag = {}
    for group,s in stats.items():
        for n in ('prior','greedy','blend'):
            assert ref[group]['all'][n]==s['all'][n],(group,n)
        selected = [x for x in available if group in ('all',x[0][0]) or
                    (group=='previous' and x[0][0]!='2018')]
        matrix = np.vstack([c for r,t,c in selected])
        yy = {n:np.concatenate([success(r[2][n]) for r,t,c in selected]) for n in ('greedy','best','cluster')}
        diag[group] = dict(coverage_before_display=dict(zip(NAMES,matrix.sum(0).tolist())),
                           any_candidate=int(matrix.any(1).sum()),
                           reference_count=len(matrix),
                           comparisons={n:dict(gained=int((yy[n]&~yy['greedy']).sum()),
                                         lost=int((~yy[n]&yy['greedy']).sum()))
                                        for n in ('best','cluster')})
    return stats,dict(coverage=diag,streaks=streak([(r,t) for r,t,c in available]))


def signature():
    return {n:checksum(ROOT/n) for n in ('motion_bank/validate.py','motion_bank/rank.npz',
            'motion_bank/fit.json','motion_bank/fit_lock.json','signal_match/followup.py',
            'signal_match/score.py','signal_match/without.py','signal_match/gate.npz')}


if __name__=='__main__':
    verify(HERE/'fit_lock.json',train_sig())
    verify(HERE/'validation_lock.json',signature())
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = [r for group in pool.map(validation,YEARS) for r in group]
    for key in MODES:
        stats,diag = package(rows,key)
        for name in ('all','previous'):
            print(key,name,[(k,m['pass5'],m['pass3'],m['p90_m']) for k,m in stats[name]['all'].items()])
        verify(HERE/(key+'.json'),stats)
        verify(HERE/(key+'_diagnostic.json'),diag)
