"""Post-score analysis of changed results at measured marks, split by capture and signal state."""
import json
import numpy as np
from pose_audit.validate import features,bands,counts,matched,record,seq,DIMENSIONS
from signal_gaps.measure import sequence
from paired.score import evaluate
from signal_match.extract import target
from fix_trust.validate import dest
from .validate import HERE,ROOT,jobs,file,load,checksum,verify


def measure(job):
    prior=load(file(job,'prediction'))
    outputs=load(file(job,'shift'))
    d=load(dest(job))
    _,a,w,y=record(job,'validation')
    with np.load(target(job),allow_pickle=False) as aux:no_mag=len(aux['MAGN'])==0
    idx=d['t'].searchsorted(y[1:,0],side='right')-1
    x=features(a,w,d['t'][idx],d['start'][0])
    before=evaluate(d['t'],prior['prior'],y,d['origin'])
    after=evaluate(d['t'],outputs['turn'],y,d['origin'])
    points=seq(y)
    pairs=[(job[0],u,v) for u,v in zip(points,points[1:])]
    flags=sequence(after[:,0],after[:,1]==1,y[1:,0])
    groups={'hand_protocol':np.full(len(idx),job[0] in ('2018','2019')),
        'flexible':np.full(len(idx),job[0] in ('2022','2025')),
        'missing_mag':np.full(len(idx),no_mag),
        'active':prior['ready'][idx],'inactive':~prior['ready'][idx],
        'all':np.ones(len(idx),bool)}
    return before,after,x,pairs,groups,flags


def report(rows):
    old,new,x=[np.vstack([r[j] for r in rows]) for j in range(3)]
    edges=[edge for r in rows for edge in r[3]]
    z={k:np.concatenate([r[5][k] for r in rows]) for k in rows[0][5]}
    groups={k:np.concatenate([r[4][k] for r in rows]) for k in rows[0][4]}
    failed=z['xy_only']
    def compare(g):
        return dict(before=counts(old[g]),after=counts(new[g]))
    cuts=json.loads((ROOT/'pose_audit/thresholds.json').read_text('utf8'))['cuts']
    metrics={}
    for j,k in enumerate(DIMENSIONS):
        options=bands(x[:,j],cuts[k])
        metrics[k]=dict(bands={n:compare(g) for n,g in options.items()},before=matched(old,edges,options),
                         after=matched(new,edges,options))
    fail=dict(n=int(failed.sum()),carried=int((failed&z['prev_bad']).sum()),
          start=int((failed&~z['prev_bad']).sum()),next_good=int((failed&z['next_joint']).sum()),
          last=int((failed&z['last']).sum()),max_streak=int(z['streak'].max()),
          from_5_to_7=int((failed&(new[:,0]<=7)).sum()),
          from_7_to_15=int((failed&(new[:,0]>7)&(new[:,0]<=15)).sum()),
          over_15=int((failed&(new[:,0]>15)).sum()))
    return dict(cohort={k:compare(g) for k,g in groups.items()},failure=fail,metrics=metrics)


def lock():
    return {k:checksum(ROOT/k) for k in ('slot_signal/diagnose.py','slot_signal/orbit.json',
        'signal_gaps/measure.py','pose_audit/thresholds.json','pose_audit/validate.py')}


if __name__=='__main__':
    verify(HERE/'diagnostic_lock.json',lock())
    result=report([measure(job) for job in jobs()])
    print(result['failure'],result['cohort']['missing_mag'])
    verify(HERE/'diagnostic.json',result)
