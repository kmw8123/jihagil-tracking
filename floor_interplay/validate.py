"""Replay timing on development traces. Never write into a source or feature cache."""
from pathlib import Path
import json
import numpy as np
from level_evidence.validate import configure
from level_evidence.timing import update
from slot_signal.level import confirm
from slot_signal.orbit import missing
from slot_signal.validate import observations,inertial,jobs,tracks,score,package,paired,isolated
from corridor_bank.combined import heading,models,local,load,ROOT,verify,checksum
from paired.score import tables

HERE=Path(__file__).resolve().parent
POLICIES=('prior','motion','confirm','extend','floor_only')


def switches(level):
    level=np.asarray(level,float)
    ok=np.isfinite(level)
    changed=np.flatnonzero((level[1:]!=level[:-1])&ok[1:]&ok[:-1])+1
    # Count an immediate return A→B→A within ten seconds (half-second updates).
    i,j=changed[:-1],changed[1:]
    bad=np.cumsum(~ok)
    bounce=((j-i<=20)&(level[j]==level[i-1])&(bad[j]==bad[i]))
    return int(len(changed)),int(bounce.sum())


def rerun(job,d,p,levels,absent):
    new=dict(d,prior=np.c_[d['prior'][:,:2],levels])
    base=isolated(dict(new,v=d['delta']),d['pts'],p)
    if absent.any():
        target,take,v=heading(job,new,absent)
        z=np.where(take,target,base)
        active=np.where(take,v,d['delta'])
    else:
        z,active,take=base,d['delta'],np.zeros(len(base),bool)
    data=dict(new,p=p,z=z,active=active,take=take)
    raw=models(job,data)['supported']
    return tracks(dict(new,v=active),dict(out=raw))['out']


def one(job,configs):
    if job not in jobs():raise ValueError('Development validation only')
    d=load(local(job))
    cache=load(local(job,'refine'))
    p=cache['p']
    old=cache['combined']
    level=d['prior'][:,2]
    np.testing.assert_array_equal(old[:,2],level)
    trial={k:old for k in POLICIES}
    eligible=job[0]=='2022' and not bool(d['pressure'])
    if eligible:
        obs=observations(job,d['t'])
        absent=missing(obs['field'][1])
        early=update(job[0],False,level,inertial(job,d),obs['combined'][0],configs)['motion']
        direct,held=confirm(level,early,d['pts'],p)
        newpaths=[]
        for name,b in [('motion',early),('confirm',direct),('extend',held)]:
            if np.array_equal(b,level,equal_nan=True):continue
            out=next((z for x,z in newpaths if np.array_equal(x,b,equal_nan=True)),None)
            if out is None:
                out=rerun(job,d,p,b,absent)
                newpaths.append((b,out))
            trial[name]=out
        trial['floor_only']=np.c_[old[:,:2],early]
    costs={}
    for k,out in trial.items():
        count,rapid=switches(out[:,2])
        edits=int(np.sum((out[:,2]!=level)&np.isfinite(level)))
        costs[k]=[count,rapid,edits,int(edits>0)]
    return score(job,d,trial),costs,eligible


def group(rows):
    all_rows={k:np.vstack([r[0][0][2][k] for r in rows]) for k in POLICIES}
    base=all_rows['prior']
    changed=base[:,2]==1
    def metrics(take):
        result={}
        old=base[take]
        hit=(old[:,1]==1)&(old[:,0]<=5.)
        for k,v in all_rows.items():
            s=v[take]
            good=(s[:,1]==1)&(s[:,0]<=5.)
            result[k]=dict(**tables(s),gain=int((~hit&good).sum()),loss=int((hit&~good).sum()))
        return result
    return dict(changed=metrics(changed),same=metrics(~changed))


def summary(rows):
    data=[r[0] for r in rows]
    report=package(data)
    report['routes']=paired(data)
    report['groups']=group(rows)
    subset=[r for r in rows if r[2]]
    report['eligible']=dict(records=len(subset),**group(subset))
    report['cost']={}
    reference=json.loads((ROOT/'corridor_bank/combined.json').read_text('utf8'))['scores']
    for yr,q in report['scores'].items():
        for key in ('pass5','pass3','p90_m','median_m','wrong_xy_only','changes_joint','floor_count'):
            if q['prior'][key]!=reference[yr]['combined'][key]:raise ValueError('Replay mismatch')
    for k in POLICIES:
        totals=np.sum([r[1][k] for r in rows],axis=0)
        report['cost'][k]=dict(zip(('switches','returns_10s','edited_ticks','edited_records'),
                                    map(int,totals),strict=True))
        q=report['scores']['all'][k]
        print(k,q['pass5'],q['pass3'],q['floor_count'],q['changes_joint'],q['gain'],q['loss'],
              report['cost'][k],flush=True)
    return report


def lock():
    sources=('floor_interplay/validate.py','floor_interplay/PLAN.md',
        'level_evidence/timing.py','level_evidence/timing.json','level_evidence/training.json',
        'slot_signal/level.py','corridor_bank/combined.json','corridor_bank/combined.py',
        'corridor_bank/model.py','corridor_bank/model.npz','corridor_bank/predict.py',
        'heading_rescue/gap.py','heading_rescue/validate.py')
    return {k:checksum(ROOT/k) for k in sources}


def main():
    verify(HERE/'lock.json',lock())
    key,configs=configure()
    if key!='motion':raise ValueError('Unexpected evidence model')
    data=[]
    for i,job in enumerate(jobs(),1):
        data.append(one(job,{key:configs[key]}))
        if i%15==0:print(i,flush=True)
    report=summary(data)
    verify(HERE/'validation.json',report)


if __name__=='__main__':main()
