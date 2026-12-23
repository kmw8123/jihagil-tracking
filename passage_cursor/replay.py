"""Paired station simulation. The advance routine takes no donor or destination."""
from collections import Counter,defaultdict
from math import dist
from types import SimpleNamespace
import numpy as np
from arc_match import transfer as baseline
from station_candidates import audit
from . import motion,check,read,save,stamp

ARMS={'strict':(False,False),'memory':(True,False),'common':(False,True),'both':(True,True)}


def source():
    return stamp('PLAN.md __init__.py motion.py replay.py ../station_candidates/local.py '
         '../station_candidates/audit.py ../station_candidates/aggregate.json ../station_passages/graph.py '
         '../arc_match/transfer.py ../arc_match/transfer.json ../signal_sequence/prepare.py')


def advance(cursor,v):
    # Callers wanting a map-supported output must use Cursor.step directly.
    # Only the paired experiment switches to inertial accumulation after refusal.
    estimate=complex(*cursor.point[:2])
    moves=0
    for dz in v:
        if abs(dz)<.05:
            continue
        action=cursor.step((dz.real,dz.imag),min(12.,1.25*abs(dz)))
        if not action:
            estimate+=dz
        else:
            estimate=complex(*cursor.point[:2])
            moves+=1
    return estimate,cursor.stop or 'complete',moves


def cases(graph,samples,rng):
    # Same sampling frame, including the short-direction exclusion, as arc_match.transfer.
    lengths=np.array([d[0] for d in samples])
    for line in graph.lines:
        a,b=max(zip(line.points,line.points[1:]),key=lambda ab:dist(ab[0][:2],ab[1][:2]))
        for left,right in [(a,b)]+([(b,a)] if line.both else []):
            start,end=complex(*left[:2]),complex(*right[:2])
            length=abs(end-start)
            budget=min(35.,.8*length)
            eligible=np.flatnonzero(lengths<=budget)
            if not len(eligible):
                continue
            near=eligible[np.argsort(budget-lengths[eligible],kind='stable')[:10]]
            ix=int(rng.choice(near))
            d,v,_=samples[ix]
            direction=(end-start)/length
            origin=start+.1*(end-start)
            yield ix,line.start,origin,v*direction,origin+d*direction


def run(graph,origin,floor,v,config,test_prefix):
    cursor=motion.Cursor(graph,(origin.real,origin.imag,floor),*config)
    if test_prefix:
        early=motion.Cursor(graph,(origin.real,origin.imag,floor),*config)
        cut=len(v)//2
        first=advance(early,v[:cut])
        left=advance(cursor,v[:cut])
        check(left==first and cursor.states==early.states,'Prefix state differs')
        # From a refusal onward the fallback is external to the online cursor.
        if cursor.stop:
            tail=left[0]
            for dz in v[cut:]:
                if abs(dz)>=.05:
                    tail+=dz
            split=(tail,left[1],left[2])
        else:
            a,b,c=advance(cursor,v[cut:])
            split=(a,b,left[2]+c)
        direct=run(graph,origin,floor,v,config,False)
        check(split==direct,'Chunking changed output')
        return direct
    return advance(cursor,v)


class Guard:
    def __init__(self,local):
        self.local=local

    def propose(self,start,delta,limit,previous=None):
        c=motion.Cursor(self.local,start)
        a=c.step(delta,limit)
        return SimpleNamespace(choices=[SimpleNamespace(end=c.point)] if a else [])


def summary(rows,arm):
    old=np.array([r['old'][0] for r in rows])
    mapped=np.array([r[arm][0] for r in rows])
    statuses=Counter(r[arm][1] for r in rows)
    complete=np.array([r[arm][1]=='complete' for r in rows],dtype=bool)
    keep=np.array([r['old'][1]=='complete' for r in rows],dtype=bool)
    return dict(terminal=statuses,commands=sum(r[arm][2] for r in rows),
                used=sum(int(r[arm][2]>0) for r in rows),retained=int((keep&complete).sum()),
                new_complete=int((~keep&complete).sum()),lost_complete=int((keep&~complete).sum()),
                scores=baseline.summary(np.column_stack((old,mapped))))


def replay(site,local,samples,lines):
    old=read('../arc_match/transfer')['sites'][site]
    groups=defaultdict(list)
    used=set()
    raw=[]
    for idx,floor,origin,v,target in cases(local,samples,np.random.default_rng(71420)):
        used.add(idx)
        raw_point,point,why,n=baseline.run(local,origin,floor,v)
        arms={k:run(local,origin,floor,v,config,k=='both') for k,config in ARMS.items()}
        # Read target for scoring only after computing every action for this example.
        rows={'old':(abs(point-target),why,n)}
        for k,(pos,status,count) in arms.items():
            rows[k]=abs(pos-target),status,count
        raw.append((abs(raw_point-target),abs(point-target)))
        groups['all'].append(rows)
        if why=='ambiguous':
            groups['later' if n else 'initial'].append(rows)
            groups['ambiguous'].append(rows)
        else:
            groups['other'].append(rows)
    score={key:{arm:summary(rows,arm) for arm in ('old',*ARMS)} for key,rows in groups.items()}
    ref=score['all']['old']
    check(baseline.summary(raw)==old['all'] and ref['terminal']==old['terminal']
          and ref['commands']==old['counts']['commands'] and ref['used']==old['counts']['used']
          and len(used)==old['donors'],'Baseline changed')
    barriers=audit.boundaries(Guard(local),lines)
    print(site,[(k,x['terminal']['complete'],x['scores']['3']['mapped'],
                 x['scores']['5']['mapped']) for k,x in score['all'].items()],flush=True)
    return dict(groups=score,boundaries=barriers,donors=len(used),prefix=len(raw)),used


def main():
    src=source()
    evidence=read('../station_candidates/aggregate')
    check(evidence['source']==audit.version() and evidence['app']==audit.signature(audit.APP),'Different app')
    samples=baseline.material()
    masks=audit.proofs(audit.APP)
    sites={}
    used=set()
    for site in ('gangnam','ddp'):
        local,lines,_=audit.local_map(audit.APP,site,masks)
        sites[site],ix=replay(site,local,samples,lines)
        used.update(ix)
    check(src==source() and evidence['app']==audit.signature(audit.APP)
          and len(used)==read('../arc_match/transfer')['unique'],'Changed inputs')
    save('replay',dict(source=src,primary='both',unique=len(used),sites=sites))


if __name__=='__main__':
    main()
