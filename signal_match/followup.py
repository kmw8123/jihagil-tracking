"""Second, explicitly retrospective, comparison on the same development split."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .score import (YEARS,VAL,HERE,checksum,verify,check,collect,grade,path,source,load,likelihood,
                    observations,votes,shift,success)
from .confidence import alternatives
from .gate import signature as gate_signature


def replay(d,models,feat,w,radio):
    base = d if radio else dict(d,prior=d['plain'])
    pts,p = likelihood(models['combined'],feat['combined'])
    alt = alternatives(base,pts,p,w)
    delta,weight = votes(base['prior'],base['v'],pts,p)
    alt['combined'] = shift(base['prior'],delta,weight,d['t'],d['start'][0],d['ref'].item())
    return alt


def one(yr):
    with np.load(HERE/'gate.npz',allow_pickle=False) as f:w=dict(f)
    models = load(yr)
    out = []
    for i in range(VAL[yr]):
        job = yr,'validation',i
        with np.load(path(job),allow_pickle=False) as f:d = dict(f)
        feat = observations(job,d['t'])
        alt = replay(d,models,feat,w,True)
        raw = replay(d,models,feat,w,False) if yr=='2022' else alt
        paths = dict(prior=d['prior'],**alt,plain=d['plain'])
        paths.update({'plain_'+k:v for k,v in raw.items()})
        row = grade(job,d,paths)
        with np.load(source(job),allow_pickle=False) as f:times=f['POSI'][1:,0]
        out.append((row,times))
    return out


def streak(records):
    # Count failures at actual annotated observations, not inferred continuous errors.
    output = {}
    for k in records[0][0][2]:
        distances = []
        unclosed = []
        runs = []
        for (_,_,scores,_,_),times in records:
            failed = scores[k][:,0]>5.
            starts = np.flatnonzero(failed & ~np.r_[False,failed[:-1]])
            ends = np.flatnonzero(failed & ~np.r_[failed[1:],False])
            for i,j in zip(starts,ends,strict=True):
                runs.append(int(j-i+1))
                if j+1<len(times):distances.append(times[j+1]-times[i])
                else:unclosed.append(times[j]-times[i])
        def med(values):return round(float(np.median(values)),2) if values else None
        output[k] = dict(runs=len(runs),unclosed=len(unclosed),longest=max(runs,default=0),
                         at_least_3=sum(r>=3 for r in runs),points_in_runs_of_3=sum(r for r in runs if r>=3),
                         observed_recovery_s=med(distances),closed=len(distances))
    return output


def signature():
    return {k:checksum(HERE/k) for k in ('followup.py','gate.npz','gate_fit.json','gate_lock.json',
                                         'validation.json','score.py')}


if __name__=='__main__':
    verify(HERE/'gate_lock.json',gate_signature())
    verify(HERE/'followup_lock.json',signature())
    with ProcessPoolExecutor(max_workers=2) as pool:
        records = [r for group in pool.map(one,YEARS) for r in group]
    stats = collect([r for r,t in records])
    check(stats)
    reference = json.loads((HERE/'validation.json').read_text())
    for yr,z in stats.items():
        print(yr,[(k,m['pass5'],m['pass3'],m['p90_m']) for k,m in z['all'].items()])
        for group,m in z.items():
            if isinstance(m,dict):
                for k in ('prior','combined','plain'):assert m[k]==reference[yr][group][k]
    verify(HERE/'followup.json',stats)
    verify(HERE/'streaks.json',streak(records))
