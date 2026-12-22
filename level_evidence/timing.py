"""Limit early display using a training-only per-record switching penalty."""
import json
import numpy as np
from floorflow.v3 import decision
from .phase import pending, phase
from .fit import HERE, rows, fit, checksum, verify
from .model import evidence
from .validate import configure


def counts(p,valid,level):
    # Accumulate the V3-confirming ticks inside the first pending phase.
    s = pending(p,valid,level)
    on = (np.maximum(p[:,0],p[:,2]) >= decision()['threshold']) & valid
    c = np.zeros(len(s),int)
    for i,z in enumerate(s):
        if z and on[i]:
            c[i] = 1
        if i and z and z == s[i-1]:
            c[i] += c[i-1]
    return c


def delayed(prior,earlier,count,minimum):
    return np.where(count >= minimum,earlier,prior)


def score(level,z,count,idx,truth):
    true_changes = int((np.diff(np.r_[level[0],truth]) != 0).sum())
    mat = []
    for threshold in range(1,decision()['duration']+1):
        est = delayed(level,z,count,threshold)
        changes = int((np.diff(est)!=0).sum())
        wrong = int((est[idx] != truth).sum())
        excess = max(0,changes-true_changes)
        mat.append((threshold,wrong,changes,excess,wrong+excess))
    return np.array(mat)


def train():
    from .model import predict, admissible, apply
    key,configs = configure()
    assert key=='motion'
    samples = list(rows())
    all_rows = []
    for k in range(4):
        model = fit([r for r in samples if r['fold']!=k],key)
        for row in samples:
            if row['fold']!=k:
                continue
            level,valid,p = row['level'],row['valid'],row['p']
            count = counts(p,valid,level)
            s = pending(p,valid,level)
            prob = predict(row['inputs'][key],model)
            step,conf = admissible(level,p,valid,prob)
            proposal = apply(level,(np.where(s == step,step,0),conf),valid&(s!=0),configs[key][1])
            allowed = np.where((s!=0)&(proposal==level+s),proposal,level)
            all_rows.append(score(level,allowed,count,row['idx'],row['truth']))
    summed = sum(all_rows)
    summed[:,0] //= len(samples)
    cols = ('minimum','wrong','switches','excess','objective')
    grid = [dict(zip(cols,map(int,row))) for row in summed]
    best = min(grid,key=lambda g:(g['objective'],g['wrong'],g['switches'],-g['minimum']))
    print(grid[0],best,grid[-1],flush=True)
    verify(HERE/'timing.json',dict(selected=best, grid=grid, records=len(samples)))


def update(site,pressure,level,o,x,configs):
    if pressure or site!='2022':
        return {key:level.copy() for key in configs}
    meta = json.loads((HERE/'timing.json').read_text('utf8'))
    _,p,valid = evidence(o,level,x)
    count = counts(p,valid,level)
    trial = phase(level,o,x,configs)
    return {key:delayed(level,z,count,meta['selected']['minimum']) for key,z in trial.items()}


def lock():
    return {name:checksum(HERE/name) for name in
            ('timing.py','phase.py','phase.json','training.json','validation_lock.json')}


if __name__=='__main__':
    verify(HERE/'timing_lock.json',lock())
    train()
