"""Diagnostic only. Keep frozen adaptive XY positions; compare floor assignments."""
import json
from pathlib import Path
import numpy as np
from signal_path.prepare import jobs,cache,load,signals,ROOT,verify,checksum
from floor_interplay.validate import switches
from paired.score import evaluate,tables
from signal_match.train import source
from .evidence import evidence_rows
from .policy import advance,debounce,POLICIES

HERE=Path(__file__).parent


def predict(job,d):
    level=d['prior'][:,2]
    choices={k:level for k in POLICIES}
    if job[0]=='2022' and not bool(d['pressure']):
        evidence=evidence_rows(job,d)
        choices={k:advance(evidence,k) for k in POLICIES}
    delayed=debounce(level) if bool(d['pressure']) else level
    return dict(prior=level,**choices,pressure=delayed,
                both=delayed if bool(d['pressure']) else choices['project'])


def one(job):
    if job not in jobs():raise ValueError('Development validation only')
    d=signals(job)
    view=load(cache(job))['view']
    choices=predict(job,d)
    np.testing.assert_array_equal(choices['prior'],view[:,2])
    with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
    results={}
    for k,l in choices.items():
        e=evaluate(d['t'],np.c_[view[:,:2],l],y,d['origin'])
        edits=int(np.sum(l!=choices['prior']))
        results[k]=e,[*switches(l),edits,int(edits>0)]
    return results


def lock():
    return {f:checksum(ROOT/f) for f in ('stable_level/PLAN.md','stable_level/RULES.md',
        'stable_level/evidence.py','stable_level/policy.py','stable_level/audit.py',
        'level_evidence/timing.py','level_evidence/timing.json','floor_interplay/validate.py',
        'signal_path/prepare.py','signal_path/base.json','corridor_bank/controller.json')}


def main():
    verify(HERE/'audit_lock.json',lock())
    rows=[one(job) for job in jobs()]
    report={}
    for k in rows[0]:
        e=np.vstack([row[k][0] for row in rows])
        costs=np.sum([row[k][1] for row in rows],axis=0)
        c=e[:,2]==1
        metrics=dict(all=tables(e),changed=tables(e[c]),same=tables(e[~c]),
                  cost=dict(zip(('switches','returns_10s','edits','records'),map(int,costs),strict=True)))
        report[k]=metrics
        q=metrics['all']
        print(k,q['pass5'],q['pass3'],q['floor_count'],q['changes_joint'],metrics['cost'],flush=True)
    verify(HERE/'audit.json',report)


if __name__=='__main__':main()
