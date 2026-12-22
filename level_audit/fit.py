"""Select timing on survey-training recordings only."""
from pathlib import Path
import numpy as np
from motion_bank.prepare import (YEARS,MODES,train_fixes,motion_file,cache,load,
                                 verify,checksum,undirected,seq)
from signal_match.train import LOCAL,source
from .hold import GRID,wait_intervals,apply

HERE=Path(__file__).resolve().parent


def has_pressure(year,i):
    if year=='2018':
        with np.load(source((year,'train',i)),allow_pickle=False) as f:
            return bool(len(f['PRES']))
    with np.load(LOCAL/year/'features'/f'train-{i:03}.npz',allow_pickle=False) as f:
        return bool(np.isfinite(f['p'][0]))


def segment(year,i,y):
    d=load(motion_file(year,i))
    z=load(cache(year,'train',i))
    j=d['t'].searchsorted(y[1:,0],side='right')-1
    assert np.all((j>=0)&(y[1:,0]-d['t'][j]<=.501))
    level=d['prior'][:,2]
    truth=y[1:,3]
    out={}
    for k in MODES:
        states=wait_intervals(d['start'][3],level,z['pts_'+k],z[k])
        pred=np.vstack([apply(level,states,policy)[j] for policy in GRID])
        out[k]=pred!=truth
    return ('pressure' if has_pressure(year,i) else 'absent',
            (year,undirected(seq(y))),np.diff(y[:,3])!=0,out)


def choose(mask,err):
    baseline=err[0]
    candidates=[]
    for i,e in enumerate(err):
        candidates.append(dict(policy=list(GRID[i]),wrong=int(e.sum()),
                     wrong_change=int(e[mask].sum()),lost=int((~baseline&e).sum()),
                     recovered=int((baseline&~e).sum())))
    best=min(candidates,key=lambda a:(a['wrong'],a['lost'],a['wrong_change'],a['policy'][0]))
    return dict(selected=best,grid=candidates)


def main():
    data=[]
    for yr in YEARS:
        data.extend(segment(yr,i,y) for i,y in enumerate(train_fixes(yr)))
        print(yr,len(data),flush=True)
    stats={}
    for group in ('pressure','absent'):
        rows=[r for r in data if r[0]==group]
        changes=np.concatenate([r[2] for r in rows])
        results={}
        for key in MODES:
            err=np.hstack([r[3][key] for r in rows])
            results[key]=choose(changes,err)
            print(group,key,results[key]['selected'],flush=True)
        stats[group]=dict(records=len(rows),routes=len(set(r[1] for r in rows)),points=len(changes),
                          changes=int(changes.sum()),**results)
    verify(HERE/'fit.json',dict(training=stats,hashes={k:checksum(HERE/k) for k in ('hold.py','fit.py')}))


if __name__=='__main__':main()
