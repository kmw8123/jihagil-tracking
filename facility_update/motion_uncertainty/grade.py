"""Compare fixed and learned uncertainty on exactly matching markers."""
from collections import Counter
from ..anchor_guard.run import m,check,np,HOME as PRIOR
from ..anchor_guard.grade import hit
from ..interactions.coverage import episodes

def summarize(entries):
    out={};recent=[]
    for key in ('guard','adaptive'):
        rows=[];counts=Counter();stats=Counter()
        for t,items,y in entries:
            r=m.score(t,items[key][0],y)
            rows.append(r)
            counts.update(episodes(hit(r)))
            if key=='guard':
                # Same windows for both arms. Count a reference at most once per type.
                mark=y[1:,0]
                check(len(mark)==len(r),'Different marker count')
                tags=np.zeros((len(r),3),bool)
                for tm,ctx in zip(t,items[key][1],strict=True):
                    for j,k in enumerate(('gps','radio','stairs')):
                        if k in ctx[0]:tags[:,j]|=(mark>=tm)&(mark<=tm+10)
                recent.append(tags)
            else:
                for accepted,_,factor in items[key][1]:
                    stats.update(accepted)
                    stats['up']+=int(factor>1.)
                    stats['down']+=int(factor<1.)
        b=np.vstack(rows)
        result=dict(metrics=m.stats(rows),episodes=dict(counts))
        if key=='guard':a=b
        else:
            changes={}
            for radius in [3,5]:
                x,z=hit(a,radius),hit(b,radius)
                changes['same'+str(radius)]=dict(gain=int((~x&z).sum()),loss=int((x&~z).sum()))
            result['recent']={}
            for j,k in enumerate(('gps','radio','stairs')):
                q=np.vstack(recent)[:,j]
                result['recent'][k]=dict(points=int(q.sum()),old=int(x[q].sum()),new=int(z[q].sum()),
                    gained=int((~x[q]&z[q]).sum()),lost=int((x[q]&~z[q]).sum()))
            result.update(activity=dict(stats),paired=changes)
        out[key]=result
    return out

def evaluate(sites,data,name):
    entries=[(t,items,m.src.label(f)) for f,t,items in data]
    total=summarize(entries)
    old=m.p.read(PRIOR/(name+'.json'))['guard']
    check(all(total['guard'][k]==old[k] for k in ('metrics','episodes')),'Control mismatch')
    groups={s:summarize([r for i,r in zip(sites,entries) if s==i]) for s in sorted(set(sites))}
    a,b=total['guard'],total['adaptive']
    stable=(b['metrics']['hit5']>=a['metrics']['hit5'] and b['metrics']['hit3']>=a['metrics']['hit3']
            and b['metrics']['p90_m']<=a['metrics']['p90_m']
            and b['episodes']['open_failure']<=a['episodes']['open_failure'])
    return dict(overall=total,by_site=groups,development=name=='development',field=False,independent=False,
                no_regression=stable)
