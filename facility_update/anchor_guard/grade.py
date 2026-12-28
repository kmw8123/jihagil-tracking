"""Evaluate complete timelines and one-event deletions after prediction only."""
from collections import Counter
from .stream import KINDS,np
from ..interactions import audit as m
from ..interactions.coverage import episodes
from tracking.train import xy


def hit(a,radius=5):
    return (a[:,0]<=radius)&(a[:,1]>0)


def first_mark(stamps,now):
    k=int(stamps.searchsorted(now,side='left'))
    return k if k<len(stamps) and stamps[k]-now<=10. else None


def count_one(c,factual,without,previous):
    # Beneficial means accepting this one measurement beats suppressing it.
    c['eligible']+=1
    a,b=factual,without
    if not np.isfinite(a[0]) or not np.isfinite(b[0]):c['either_missing']+=1
    else:
        d=float(a[0]-b[0])
        c['worse_by_over_1m']+=int(d>1.)
        c['better_by_over_1m']+=int(d< -1.)
        c['identical_1mm']+=int(abs(d)<=.001)
    for tag,r,require_floor in [('horizontal_5',5,False),('same_3',3,True),('same_5',5,True)]:
        x=a[0]<=r and (not require_floor or a[1]>0)
        y=b[0]<=r and (not require_floor or b[1]>0)
        c[tag+'_helped']+=int(x and not y)
        c[tag+'_hurt']+=int(y and not x)
        if tag=='same_5' and previous is not None:
            state='retain' if previous else 'recover'
            c[state+'_eligible']+=1
            c[state+'_actual']+=int(x)
            c[state+'_omitted']+=int(y)


def arm(data,key):
    events={k:Counter() for k in KINDS}
    covered={k:set() for k in KINDS}
    allrows=[]
    ep=Counter()
    for seq,(t,item,y) in enumerate(data):
        out,log,trials=item[key]
        scores=m.score(t,out,y)
        allrows.append(scores)
        ep.update(episodes(hit(scores)))
        z=xy(y[1:],y[0,1:3])
        stamps=y[1:,0]
        for _,blocked in log:
            for k in blocked:events[k]['blocked_ticks']+=1
        for i,kind,path in trials:
            c=events[kind]
            c['accepted_ticks']+=1
            k=first_mark(stamps,t[i])
            if k is None:
                c['no_checkpoint']+=1
                continue
            covered[kind].add((seq,k))
            j=int(t.searchsorted(stamps[k],side='right'))-1
            if not i<=j<i+len(path):raise ValueError('Observation window')
            row=path[j-i]
            valid=stamps[k]-t[j]<=.501 and np.isfinite(row).all()
            actual=scores[k,:2]
            without=(np.linalg.norm(z[k]-row[:2]),int(row[2]==y[k+1,3])) if valid else (np.inf,0)
            previous=None
            if t[i]-y[k,0]<=10 and k>0:
                previous=bool(scores[k-1,0]<=5 and scores[k-1,1])
            count_one(c,actual,without,previous)
    for k in events:
        c=events[k]
        c['unique_observed_markers']=len(covered[k])
        m.src.check(c['eligible']+c['no_checkpoint']==c['accepted_ticks'],'Event denominator')
    return dict(metrics=m.stats(allrows),episodes=dict(ep),one_event=events),np.vstack(allrows)


def report(rows,dev):
    data=[(t,items,m.src.label(f)) for f,t,items in rows]
    base,a=arm(data,'base')
    guard,b=arm(data,'guard')
    if dev:
        prev=m.p.read(m.HERE/'replay.json')['group']['all']['scores']['distance']
    else:
        prev=m.read('validation')['table']['learned_20'].copy()
        prev.pop('used')
    m.src.check(prev==base['metrics'],'Original score mismatch')
    paired={}
    for key,r in [('same3',3),('same5',5)]:
        x=hit(a,r)
        y=hit(b,r)
        paired[key]=dict(gain=int(sum(~x&y)),loss=int(sum(x&~y)))
    paired['horizontal_5']=dict(gain=int(sum((a[:,0]>5)&(b[:,0]<=5))),
                                loss=int(sum((a[:,0]<=5)&(b[:,0]>5))))
    paired['worse_over_1m']=int(sum(b[:,0]>a[:,0]+1))
    paired['better_over_1m']=int(sum(a[:,0]>b[:,0]+1))
    passed=(guard['metrics']['hit3']>=base['metrics']['hit3'] and
            guard['metrics']['hit5']>=base['metrics']['hit5'] and
            guard['episodes']['open_failure']<=base['episodes']['open_failure'])
    return dict(base=base,guard=guard,paired=paired,criterion=passed,
               development=dev,independent=False,field=False,modalities=list(KINDS) if dev else ['gps'])
