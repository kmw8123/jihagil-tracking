"""Replay fixed XY positions on all existing development records. No function fits on labels."""
import json
import numpy as np
from floor_interplay.validate import switches
from signal_path.prepare import score,package,paired
from .diagnose import HERE,jobs,cache,load,signals,ROOT,checksum,verify,lock as diagnostic_lock
from .evidence import observe
from .policy import POLICIES,predict,Live,FIELDS


def one(job):
    if job not in jobs():raise ValueError('Development records only')
    d=signals(job)
    prior=load(cache(job,'best'))['view']
    eligible=job[0]=='2022' and not bool(d['pressure'])
    if eligible:
        row=observe(job,d,prior)
        levels=predict(row)
        live=Live('anchored')
        out=np.array([live.step(**{k:row[k][i] for k in FIELDS}) for i in range(len(prior))])
        np.testing.assert_array_equal(out,levels['anchored'])
    else:
        levels={k:prior[:,2] for k in POLICIES}
    paths={'prior':prior}
    costs={}
    for name,l in levels.items():
        paths[name]=np.c_[prior[:,:2],l]
    for name,p in paths.items():
        np.testing.assert_array_equal(p[:,:2],prior[:,:2])
        edited=int(np.sum(p[:,2]!=prior[:,2]))
        costs[name]=[*switches(p[:,2]),edited,int(edited>0)]
    return score(job,d,paths),costs,len(prior),eligible


def summary(rows):
    scored=[r[0] for r in rows]
    report=package(scored)
    report['routes']=paired(scored)
    report['cost']={}
    report['clock']=dict(records=len(rows),ticks=sum(n for _,_,n,_ in rows),
                  active_records=sum(int(q) for *_,q in rows),
                  active_ticks=sum(n for _,_,n,q in rows if q))
    ref=json.loads((ROOT/'signal_path/replay.json').read_text('utf8'))['scores']
    for site,cases in report['scores'].items():
        for k in ('pass5','pass3','floor_count','changes_joint','p90_m','wrong_xy_only'):
            if cases['prior'][k]!=ref[site]['live'][k]:raise ValueError('Different baseline')
    for k,r in report['scores']['all'].items():
        count=np.sum([row[1][k] for row in rows],axis=0)
        report['cost'][k]=dict(zip(('switches','returns_10s','edited','records'),map(int,count),strict=True))
        print(k,r['pass5'],r['pass3'],r['floor_count'],r['changes_joint'],r['gain'],r['loss'],count)
    return report


def lock():
    return {p:checksum(ROOT/p) for p in ('level_evidence/continuity/diagnostic_lock.json',
           'level_evidence/continuity/diagnostic.json','level_evidence/continuity/policy.py',
           'level_evidence/continuity/validate.py','level_evidence/continuity/RULES.md',
           'level_evidence/timing.json','level_evidence/timing.py','floor_interplay/validate.py')}


def main():
    verify(HERE/'diagnostic_lock.json',diagnostic_lock())
    verify(HERE/'validation_lock.json',lock())
    rows=[]
    for i,job in enumerate(jobs(),1):
        rows.append(one(job))
        if i%15==0:print(i,flush=True)
    verify(HERE/'validation.json',summary(rows))


if __name__=='__main__':main()
