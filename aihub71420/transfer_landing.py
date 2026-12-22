"""Experimental guard on the two-scan rule. No training landmarks from development walks."""
from collections import Counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from landing_context.validate import train as train_landings,height
from landing_context.model import match
from .transfer_context import follow
from .transfer_data import observe
from .transfer_fusion import proposals
from .transfer_eval import score_walk,summary,REF,HERE,pm
from .transfer_train import hashfile
from .importer import ROOT


def guarded(level,proposed,support,take):
    result=level.copy()
    base=active=None
    age=streak=opposed=stable=0
    used=False
    for i,f in enumerate(level):
        if not np.isfinite(f) or f!=base or take[i]:
            base=f
            active=None
            age=streak=opposed=stable=0
            used=False
            continue
        stable+=1
        candidate=proposed[i]
        reliable=(np.isfinite(candidate) and candidate!=f and
                  support[i]>=.12 and stable>=24)
        if active is None:
            if not reliable or used:
                streak=0
                continue
            streak=streak+1 if i>0 and candidate==proposed[i-1] else 1
            if streak<2:
                continue
            active=candidate
            used=True
            age=opposed=0
        age+=1
        opposed=0 if candidate==active else opposed+1
        if age>30 or opposed>=12:
            active=None
            continue
        result[i]=active
    return result


def run(job,mode):
    d=pm.load(pm.cache(job,mode))
    screen=pm.load(pm.final_file(job,mode))['screen']
    ev=observe(job,mode,d['start'][0])
    votes,_=proposals(job[0],ev,d['t'])
    views={'baseline':screen}
    counts=Counter()
    bank=train_landings(job[0])[0]
    h=height(job,d['t'])
    for k in ('local','augmented'):
        v=follow(d,screen,votes[k])
        level=screen[:,2]
        proposed=v[:,2]
        interested=np.isfinite(proposed)&(proposed!=level)
        dest=np.where(interested,proposed,np.nan)
        # Compare prior screen with the training walk entering and leaving each floor.
        _,support=match(bank,screen,d['v'],h,level,dest)
        counts[k+'_possible_ticks']=int(interested.sum())
        counts[k+'_matching_ticks']=int((support>=.12).sum())
        floors=guarded(level,proposed,support,d['take'])
        counts[k+'_accepted_ticks']=int((floors!=level).sum())
        views[k+'_xy']=np.c_[v[:,:2],level]
        views[k+'_floor']=np.c_[screen[:,:2],floors]
        views[k]=np.c_[v[:,:2],floors]
        if mode!='full':
            np.testing.assert_allclose(views[k],screen,atol=1.e-7,rtol=0.,equal_nan=True)
    for k in ['baseline','local','augmented']:
        for name,value in pm.returns(views[k][:,2]).items():
            counts[k+'_'+name]+=int(value)
    return score_walk(job,d,views),counts


def main():
    meta={'source_sha256':hashfile(HERE/'transfer_landing.py'),'modes':{}}
    for mode in pm.MODES:
        rows=[];counts=Counter()
        for job in pm.jobs():
            row,c=run(job,mode)
            rows.append(row)
            counts.update(c)
        report=summary(rows)
        if report['baseline']['pass5']!=REF[mode]['scores']['all']['selected']['pass5']:
            raise ValueError('Wrong baseline')
        meta['modes'][mode]={'counts':dict(counts),'scores':report}
        print(mode,dict(counts),flush=True)
        for k,v in report.items():
            print(k,v['pass3'],v['pass5'],v['floor_count'],v['changes_joint'],flush=True)
    (ROOT/'walking-landing.json').write_text(json.dumps(meta,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
