"""Preflight on development recordings only. No evaluation or reference CSV reader."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
import re
import numpy as np
from threadpoolctl import threadpool_limits
from . import research18
from route_transfer import infer,online_check,train
from signal_match import extract

YEAR='2018'
HERE=Path(__file__).resolve().parent


def verify(i,blob,engine,bank,files):
    job=YEAR,i,'research'
    a=infer.get(*job,files)
    ref=online_check.replay('research',a['s'],a['v'],a)[0]
    # Training for 2018 and all its validation walks contain pressure.
    with np.load(train.p.pm.cache((YEAR,'validation',i),'full'),allow_pickle=False) as d:
        if not bool(d['pressure']):
            raise ValueError('Recompute comparator for missing pressure')
        launch=d['start']
    sensors=engine.SENSORS.findall(blob)
    data=engine.predict(bank,b'\n'.join(sensors),launch)
    expected=dict(t=a['t'],base=a['s'],view=ref)
    n=len(ref)
    cut=data['t'][n//2]
    short=b'\n'.join(line for line in sensors if float(line.split(b';',2)[1])<=cut)
    half=engine.predict(bank,short,launch)
    m=len(half['t'])
    if abs(m-n//2)>1:
        raise ValueError('Incomplete prefix')
    peak=0.
    for k,x in expected.items():
        for q in (data,half):
            y=q[k]
            delta=np.abs(y-x[:len(y)])
            if not np.isfinite(delta).all():
                raise ValueError('Missing development ticks')
            peak=max(peak,float(delta.max()))
            if peak>1.e-5:
                raise ValueError(('Development mismatch',i,k,len(y),peak))
    if len(data['t'])!=n:
        raise ValueError('Changed full length')
    return n,m,peak


def run(group):
    part,workers=group
    with threadpool_limits(limits=1):
        files=infer.frozen()
        bank=research18.prepare()
        logs=[]
        for i,blob in extract.records(YEAR,'validation'):
            if i%workers==part:
                row=verify(i,blob,research18,bank,files)
                logs.append(row)
                print('development',i,*row,flush=True)
        return logs


def main():
    workers=2
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows=sum(ex.map(run,[(i,workers) for i in range(workers)]),[])
    n,m,d=zip(*rows)
    if len(n)!=15 or sum(n)!=8663:
        raise ValueError('Incomplete development parity')
    results=dict(walks=len(n),ticks=sum(n),prefixes=sum(m),max_abs=max(d))
    sources={k:train.digest(HERE/k) for k in ['check18.py','lower18.py','upper18.py','research18.py']}
    train.dump(HERE/'parity.json',dict(source=sources,research=results))
    print(results,flush=True)


if __name__=='__main__':
    main()
