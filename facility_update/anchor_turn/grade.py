"""Scoring after the prediction seal, original reference and omission rules unchanged."""
from collections import Counter
from ..anchor_guard.run import m,check,np,HOME as PRIOR
from ..anchor_guard.grade import hit
from ..interactions.coverage import episodes

def summarize(entries):
    out={}
    for key in ('guard','all_pairs','stairs_only'):
        rows=[];counts=Counter();stats=Counter()
        for t,items,y in entries:
            r=m.score(t,items[key][0],y)
            rows.append(r)
            counts.update(episodes(hit(r)))
            if key!='guard':
                for kind,moved,_,_ in items[key][1]:
                    stats['rotated']+=int(moved)
                    if kind!='none':stats[kind]+=1
        b=np.vstack(rows)
        result=dict(metrics=m.stats(rows),episodes=dict(counts))
        if key=='guard':a=b
        else:
            changes={}
            for radius in [3,5]:
                x,z=hit(a,radius),hit(b,radius)
                changes['same'+str(radius)]=dict(gain=int((~x&z).sum()),loss=int((x&~z).sum()))
            changes['worse1']=int((b[:,0]>a[:,0]+1).sum())
            changes['better1']=int((b[:,0]+1<a[:,0]).sum())
            result.update(activity=dict(stats),paired=changes)
        out[key]=result
    return out

def evaluate(sites,data,name):
    entries=[(t,items,m.src.label(f)) for f,t,items in data]
    total=summarize(entries)
    old=m.p.read(PRIOR/(name+'.json'))['guard']
    check(all(total['guard'][k]==old[k] for k in ('metrics','episodes')),'Control mismatch')
    groups={s:summarize([r for i,r in zip(sites,entries) if s==i]) for s in sorted(set(sites))} if name=='development' else {}
    a,b=total['guard'],total['all_pairs']
    stable=(b['metrics']['hit5']>=a['metrics']['hit5'] and b['metrics']['hit3']>=a['metrics']['hit3']
            and b['metrics']['p90_m']<=a['metrics']['p90_m']
            and b['episodes']['open_failure']<=a['episodes']['open_failure'])
    return dict(overall=total,by_site=groups,development=name=='development',field=False,independent=False,
                no_regression=stable if b['activity']['rotated'] else None)
