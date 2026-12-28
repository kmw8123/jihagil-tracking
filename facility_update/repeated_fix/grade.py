"""No feedback into prediction. Histories scored only after locking forecasts."""
from collections import Counter
from ..anchor_guard.run import m,check,np,HOME as PRIOR
from ..anchor_guard.grade import first_mark,count_one,hit
from ..interactions.coverage import episodes
from tracking.train import xy


def summarize(entries):
    arrays={'guard':[],'repeat':[]}
    rates=Counter()
    intervention=Counter()
    for t,items,y in entries:
        for k in arrays:arrays[k].append(m.score(t,items[k][0],y))
        _,states,trials=items['repeat']
        rates.update(tag for tag in states if tag!='none')
        z=xy(y[1:],y[0,1:3])
        times=y[1:,0]
        for i,_,short in trials:
            k=first_mark(times,t[i])
            if k is None:
                intervention['no_checkpoint']+=1
                continue
            j=int(t.searchsorted(times[k],side='right'))-1
            q=short[j-i]
            valid=times[k]-t[j]<=.501 and np.isfinite(q).all()
            omitted=(np.linalg.norm(z[k]-q[:2]),q[2]==y[k+1,3]) if valid else (np.inf,False)
            count_one(intervention,arrays['repeat'][-1][k],omitted,None)
    out={}
    for k,seq in arrays.items():
        counts=Counter()
        for q in seq:counts.update(episodes(hit(q)))
        out[k]=dict(metrics=m.stats(seq),episodes=dict(counts))
    a,b=[np.vstack(q) for q in arrays.values()]
    paired={}
    for radius in (3,5):
        x=hit(a,radius);y=hit(b,radius)
        paired['m'+str(radius)]=dict(gain=int(sum(y&~x)),loss=int(sum(x&~y)))
    paired['worse_over_1m']=int(sum(b[:,0]>a[:,0]+1))
    paired['better_over_1m']=int(sum(a[:,0]>b[:,0]+1))
    both=np.isfinite(a[:,0])&np.isfinite(b[:,0])
    paired['worst_increase_m']=round(float(np.maximum(0,b[both,0]-a[both,0]).max()),3)
    q=arrays['guard']
    both_miss=[np.r_[False,(~hit(a)&~hit(b))[:-1]] for a,b in zip(q,arrays['repeat'])]
    mask=np.concatenate(both_miss)
    paired['joint_prior_failure']=int(mask.sum())
    paired['next_hit_guard']=int(hit(a)[mask].sum())
    paired['next_hit_repeat']=int(hit(b)[mask].sum())
    check(intervention['eligible']+intervention['no_checkpoint']==rates['released'],'Lost intervention')
    out.update(paired=paired,attempts=dict(rates),single_release=dict(intervention))
    return out


def evaluate(sites,data,name):
    entries=[(t,items,m.src.label(f)) for f,t,items in data]
    total=summarize(entries)
    old=m.p.read(PRIOR/(name+'.json'))['guard']
    check(all(total['guard'][k]==old[k] for k in ('metrics','episodes')),'Control mismatch')
    bysite={s:summarize([r for i,r in zip(sites,entries) if s==i]) for s in sorted(set(sites))} if name=='development' else {}
    a,b=total['guard'],total['repeat']
    passes=(b['metrics']['hit5']>=a['metrics']['hit5'] and b['metrics']['hit3']>=a['metrics']['hit3']
            and b['metrics']['p90_m']<=a['metrics']['p90_m']
            and b['episodes']['open_failure']<=a['episodes']['open_failure'])
    return dict(overall=total,by_site=bysite,development=name=='development',field=False,independent=False,
                no_regression=passes if total['attempts'].get('released') else None)
