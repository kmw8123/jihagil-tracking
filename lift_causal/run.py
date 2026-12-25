"""Frozen signal streams, replay decisions before reading development grades."""
from hashlib import sha256
import numpy as np
from threadpoolctl import threadpool_limits
from lift_inertial import model, signals, review, run
from lift_inertial.signals import require, prior
from . import clock
from .clock import HERE
from .fusion import SCENARIOS,POLICIES,replay

FROZEN=HERE/'freeze.json'
REPORT=HERE/'report.json'
GROUPS=('all','insufficient_pressure','with_pressure')


def stamp():
    return {name:review.stamp(HERE/name) for name in (
        'PLAN.md','clock.py','fusion.py','run.py','../lift_inertial/freeze.json',
        '../lift_inertial/aggregate.json','../carry_pressure/portable.json','../carry_pressure/export.py')}


def timed(records,received,learner):
    old=[]
    result=[]
    for first in range(0,len(records),40):
        raw=records[first:first+40]
        proposals=[model.pairs(x) for x in raw]
        for j,(p,s,x) in enumerate(zip(proposals,model.predict(learner,proposals),raw,strict=True)):
            times=received[first+j]
            require(len(times)==len(x),'Mismatched bins')
            decisions=model.decide(p,s)
            decisions.setflags(write=False)
            old.append((decisions,model.offline(p,s)))
            rows=[]
            for i,d in decisions:
                k=np.searchsorted(p.index,i)
                require(p.index[k]==i and p.sign[k]==d,'Mismatched prediction')
                rows.append((float(times[i]),int(i),int(d),float(s[k])))
            result.append(rows)
    require(run.signature(old)==clock.HISTORY['seal']['signature'],'Changed accelerometer replay')
    return result


def signature(out):
    h=sha256()
    for mode in SCENARIOS:
        for record in out[mode]:
            for policy in POLICIES:
                v=record[policy]
                h.update(np.asarray([len(v)],'<i8').tobytes())
                h.update(np.asarray(v,'<f8').tobytes())
    return h.hexdigest()


def project():
    pin=stamp()
    pressure,received,d=clock.clocks()
    learner,fitted=run.fit()
    raw,source=signals.cache('validation')
    require(source==clock.HISTORY['seal']['validation'] and len(raw)==943,'Fixed cohort')
    events=timed(raw,received,learner)
    out={mode:[] for mode in SCENARIOS}
    checks=0
    for q,e in zip(pressure,events,strict=True):
        end=float(q[-1,0])
        cut=end/2
        q=q[q[:,1]>0]
        for mode in SCENARIOS:
            result=replay(q,e,end,mode)
            half=replay(q[q[:,0]<=cut],[v for v in e if v[0]<=cut],cut,mode)
            for policy in POLICIES:
                require([v for v in result[policy] if v[0]<=cut]==half[policy],'Noncausal prefix')
                checks+=1
            out[mode].append(result)
    seal=dict(source=pin,accelerometer=fitted['model']['weights'],pressure=clock.PORTABLE['package']['sha256'],
              clock=d,signature=signature(out),prefix_checks=checks,records=len(events))
    require(stamp()==pin,'Changed implementation')
    run.save(FROZEN,seal)
    print('Decisions frozen',len(events),checks,flush=True)
    return out,seal


def masks(t,pred):
    up,down=pred.T
    wrong=((t>0)&down)|((t<0)&up)
    missed=(t!=0)&~(up|down)
    return dict(correct=(t!=0)&~missed&~wrong,opposite=wrong,other=(t==0)&(up|down))


def score(t,who,act,flags,first):
    # Each baseline comparison uses the very same activities and people.
    summary={}
    for policy,pred in flags.items():
        r=run.score(t,who,act,pred)
        summary[policy]={k:r[k] for k in ('totals','up','down','both','other')}
        summary[policy]['first']=dict(correct=int(((t!=0)&(first[policy]==t)).sum()),
                 wrong=int(((t!=0)&(first[policy]==-t)).sum()),omitted=int(((t!=0)&(first[policy]==0)).sum()))
    diffs={}
    tests={k:masks(t,v) for k,v in flags.items()}
    for base in ('pressure','immediate'):
        pair={}
        for key in ('correct','opposite','other'):
            select=(t==0) if key=='other' else (t!=0)
            pair[key]=prior.delta(tests[base][key][select],tests['wait'][key][select],who[select])
        diffs[base]=pair
    return dict(policies=summary,wait_minus=diffs,people=len(set(who)),riders=len(set(who[t!=0])))


def grade(rows,seal):
    require(review.read(FROZEN)==seal and signature(rows)==seal['signature'],'Unsealed predictions')
    x,y,who,act=prior.rows('validation',prior.assignment())
    target=run.directions(y)
    filters=dict(all=np.ones(len(x),bool),insufficient_pressure=x[:,24]==0,with_pressure=x[:,24]==1)
    results={}
    for scene,decisions in rows.items():
        first={}
        flags={}
        for k in POLICIES:
            seq=[[d for _,d in r[k]] for r in decisions]
            first[k]=np.array([z[0] if z else 0 for z in seq])
            flags[k]=np.array([[(d in z) for d in (1,-1)] for z in seq],bool)
        results[scene]={key:score(target[m],who[m],act[m],
                                {k:v[m] for k,v in flags.items()},{k:v[m] for k,v in first.items()})
                         for key,m in filters.items()}
    return dict(seal=seal,results=results,station_accuracy=False,independent_test=False)


def verify(doc):
    run.verify(clock.HISTORY)
    seal=doc['seal']
    require(not doc['station_accuracy'] and not doc['independent_test'] and review.read(FROZEN)==seal
            and seal['prefix_checks']==8487 and seal['source']==stamp() and seal['records']==943
            and seal['accelerometer']==clock.HISTORY['seal']['model']
            and seal['pressure']==clock.PORTABLE['package']['sha256'],'Provenance')
    results=doc['results']
    require(set(results)==set(SCENARIOS),'Missing scenario')
    for g in GROUPS:
        prior_result=clock.HISTORY['groups'][g]['prior']
        require(prior_result==results['observed'][g]['policies']['pressure']['totals'],'Legacy mismatch')
        require(results['missing'][g]['policies']['immediate']['totals']==
                clock.HISTORY['groups'][g]['stream']['totals'],'Inertial mismatch')
        miss=results['missing'][g]['policies']['pressure']['totals']
        require(miss['omitted']==miss['elevator'] and not miss['false_alarm'],'No barometer')
        for scene in SCENARIOS:
            item=results[scene][g]
            require(item['people']==clock.HISTORY['groups'][g]['people'] and
                    item['riders']==clock.HISTORY['groups'][g]['stream']['detected']['people'],'Groups')
            for k in POLICIES:
                r=item['policies'][k]
                t=r['totals']
                names=('correct_direction_only','opposite_at_least_once','omitted')
                require(t['elevator']==sum(t[name] for name in names)==prior_result['elevator']
                    and sum(r['first'].values())==t['elevator'] and r['first']['omitted']==t['omitted']
                    and r['first']['correct']>=t['correct_direction_only']
                    and r['both']<=t['opposite_at_least_once']
                    and t['other']==prior_result['other']==sum(z[1] for z in r['other'].values())
                    and sum(z[0] for z in r['other'].values())==t['false_alarm']
                    and all(r['up'][name]+r['down'][name]==t[name] for name in names),'Denominator')
                if k!='wait':
                    for a,b in [('correct',names[0]),('opposite',names[1]),('other','false_alarm')]:
                        d=item['wait_minus'][k][a]
                        require(d['gain']-d['lost']==item['policies']['wait']['totals'][b]-t[b],
                                'Unpaired changes')


def main():
    with threadpool_limits(limits=1):
        answer=grade(*project())
        verify(answer)
        run.save(REPORT,answer)
    for scene,scored in answer['results'].items():
        for policy,data in scored['all']['policies'].items():
            print(scene,policy,data['totals'],data['first'])


if __name__=='__main__':
    main()
