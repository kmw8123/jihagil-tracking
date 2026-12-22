"""Regularized robust regression on real training chords. No validation needed."""
from pathlib import Path
import numpy as np
from signal_match.score import seq,undirected
from corridor_bank.train import (inertial,apply_guard,load_config,train_fixes,YEARS,load,
                      motion_file,destination,folds,clock,ROOT,verify,checksum)
from .model import evidence,basis,adjust

HERE = Path(__file__).resolve().parent


def integrate(v,end):
    return np.diff(np.cumsum(np.vstack((np.zeros((1,v.shape[1])),v)),axis=0)[end],axis=0)


def train_rows(yr):
    markers = list(train_fixes(yr))
    fold = folds(markers)
    for i,y in enumerate(markers):
        d = load(motion_file(yr,i))
        h = load(destination(yr,i))
        if fold[i]!=h['s']:
            raise ValueError('Wrong held-out training route')
        o = inertial((yr,'train',i),d)
        v = apply_guard(o,d['v'],*load_config())
        level = np.where(np.isfinite(d['prior']).all(1),d['prior'][:,2],np.nan)
        x = evidence(h['pts'],h['p'].astype(float),level,v,np.zeros(len(v),bool))
        idx,truth = clock(d,y)
        end = np.r_[0,idx+1]
        target = np.diff(np.r_[d['ref'].item(),truth])
        elapsed = np.diff(y[:,0])
        valid = (np.diff(y[:,3])==0)&(elapsed>=2.)&(elapsed<=120.)
        valid &= (abs(target)>=4.)&(abs(target)<=3.8*elapsed)
        current = integrate(v[:,None],end).ravel()
        valid &= abs(current)>=3.
        design = integrate(basis(v,x),end)
        yield dict(v=v,x=x,end=end,fold=fold[i],target=target[valid],current=current[valid],
                   use=valid,design=design[valid],route=(yr,undirected(seq(y))))


def solve(rows):
    d = np.vstack([r['design'] for r in rows])
    c = np.concatenate([r['current'] for r in rows])
    y = np.concatenate([r['target'] for r in rows])-c
    norm = np.maximum(6.,abs(c))
    # Penalize angular and fractional errors in the same physical units.
    d,y = d/norm[:,None],y/norm
    w = np.ones(len(y))
    for _ in range(8):
        kernel = (d.conj().T*w)
        beta = np.linalg.solve((kernel@d).real+np.eye(d.shape[1]),(kernel@y).real)
        w = np.minimum(1.,.2/np.maximum(1.e-9,abs(y-d@beta)))
    return beta


def stats(rows,betas):
    est = []
    for r in rows:
        corrected = adjust(r['v'],r['x'],betas[r['fold']])['joint']
        movement = integrate(corrected[:,None],r['end']).ravel()[r['use']]
        est.append(np.c_[r['target'],r['current'],movement])
    true,before,after = np.vstack(est).T
    def metric(z):
        return dict(n=len(z),median_error=round(float(np.median(abs(z-true))),4),
                    within_5m=int((abs(z-true)<=5.).sum()),
                    median_deg=round(float(np.median(abs(np.angle(z*true.conj())))*180/np.pi),4),
                    median_distance_bias=round(float(np.median(abs(z)/abs(true)-1.)),5))
    return dict(prior=metric(before),joint=metric(after))


def lock():
    return {name:checksum(ROOT/name) for name in ('heading_support/fit.py','heading_support/model.py',
      'corridor_bank/crossfit.py','corridor_bank/crossfit.json','corridor_bank/train.py',
      'vertical_stride/guard.json','vertical_stride/guard.py','signal_match/gate.py')}


def main():
    verify(HERE/'training_lock.json',lock())
    rows = []
    counts = {}
    for yr in YEARS:
        year = list(train_rows(yr))
        rows.extend(year)
        counts[yr] = sum(len(r['target']) for r in year)
        print(yr,len(year),counts[yr],flush=True)
    folds = []
    for k in range(4):
        keep = [r for r in rows if r['fold']!=k]
        assert not ({r['route'] for r in keep}&{r['route'] for r in rows if r['fold']==k})
        folds.append(solve(keep))
    beta = solve(rows).round(10)
    result = dict(records=len(rows),routes=len(set(r['route'] for r in rows)),segments=counts,
                  development_on_train=stats(rows,folds),beta=beta.tolist())
    print(result['development_on_train'],beta,flush=True)
    verify(HERE/'training.json',result)


if __name__=='__main__':main()
