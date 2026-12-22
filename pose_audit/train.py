"""Determine empirical sensor ranges on training only. No identifiers or traces exported."""
from pathlib import Path
import numpy as np
from signal_match.train import N,VAL,YEARS,source,verify,checksum,ROOT
from .signals import features,thresholds

HERE=Path(__file__).resolve().parent


def record(job,expected):
    yr,part,i=job
    if part not in ('train','validation') or part!=expected or yr not in YEARS:
        raise ValueError('Incorrect development split')
    if not 0<=i<(N if part=='train' else VAL)[yr]:
        raise ValueError('Incorrect development index')
    with np.load(source(job),allow_pickle=False) as f:
        keys=sorted(f.files)
        a,w,y=f['ACCE'],f['GYRO'],f['POSI']
    return keys,a,w,y


def train_data():
    report={}
    all_x=[]
    for yr in YEARS:
        cols=set()
        chunks=[]
        for i in range(N[yr]):
            keys,a,w,y=record((yr,'train',i),'train')
            cols.update(keys)
            start=y[0,0]
            ends=start+.5*np.floor((y[1:,0]-start)*2.)
            chunks.append(features(a,w,ends,start))
        x=np.vstack(chunks)
        report[yr]=dict(records=len(chunks),markers=len(x),valid=int(np.isfinite(x).all(1).sum()),
                        columns=sorted(cols))
        print(yr,len(x),report[yr]['valid'],flush=True)
        all_x.append(x)
    return dict(training=report,cuts=thresholds(np.vstack(all_x)))


def lock():
    return {p:checksum(ROOT/p) for p in ('pose_audit/PLAN.md','pose_audit/signals.py',
            'pose_audit/train.py','tracking/motion.py','signal_match/train.py')}


if __name__=='__main__':
    verify(HERE/'train_lock.json',lock())
    result=train_data()
    print(result['cuts'])
    verify(HERE/'thresholds.json',result)
