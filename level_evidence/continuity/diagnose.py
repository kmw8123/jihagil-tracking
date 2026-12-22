"""Retrospective analysis, independent of the display policy."""
from pathlib import Path
import numpy as np
from signal_match.train import source,ROOT,checksum,verify
from paired.score import evaluate
from .evidence import jobs,cache,load,signals,smooth,observe

HERE=Path(__file__).parent


def diagnose(job):
    if job not in jobs():raise ValueError('Development only')
    d=signals(job)
    prior=load(cache(job,'best'))['view']
    pressure=bool(d['pressure'])
    if not pressure:
        a=observe(job,d,prior)
        q={k:smooth(a[k],8) for k in ('mass','local','wifi','mag')}
    with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
    e=evaluate(d['t'],prior,y,d['origin'])
    i=d['t'].searchsorted(y[1:,0],side='right')-1
    rows=[]
    for j in np.flatnonzero(e[:,1]==0):
        t=i[j]
        prev=int(y[j,3])
        truth=int(y[j+1,3])
        shown=int(prior[t,2])
        # Post-score attribution. These clocks and labels never enter the live policy.
        before=prior[max(0,t-20):t,2]
        after=prior[t+1:t+21,2]
        s=dict(missing=not pressure,xy_ok=e[j,0]<=5.,changed=prev!=truth,
               still_previous=(prev!=truth and shown==prev),
               true_within_10s=(after==truth).any(),true_within_3s=(after[:6]==truth).any(),
               true_in_past_10s=(before==truth).any(),off_by_one=abs(shown-truth)==1)
        if not pressure:
            for k,v in q.items():
                s[k+'_favors_correct']=v[t,truth]>v[t,shown]
                s[k+'_favors_previous']=v[t,truth]<v[t,shown]
            s['right_motion']=a['pending'][t]==np.sign(truth-shown)
            s['earlier_correct']=a['early'][t]==truth
        rows.append(s)
    return rows


def counts(rows):
    return dict(n=len(rows),**{k:sum(int(r[k]) for r in rows) for k in rows[0]})


def lock():
    return {p:checksum(ROOT/p) for p in ('level_evidence/continuity/PLAN.md','level_evidence/continuity/evidence.py',
        'level_evidence/continuity/diagnose.py','signal_path/replay.json','signal_path/survey.py',
        'signal_path/prepare.py','stable_level/evidence.py')}


def main():
    verify(HERE/'diagnostic_lock.json',lock())
    data=[r for job in jobs() for r in diagnose(job)]
    missing=[r for r in data if r['missing']]
    other=[r for r in data if not r['missing']]
    result=dict(pressure=counts(other),no_pressure=counts(missing),
                no_pressure_xy_ok=counts([r for r in missing if r['xy_ok']]))
    verify(HERE/'diagnostic.json',result)
    print(result)


if __name__=='__main__':main()
