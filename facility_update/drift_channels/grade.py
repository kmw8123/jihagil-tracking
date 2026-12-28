from collections import Counter
from ..anchor_guard.run import m,np,check
from ..interactions.coverage import episodes
from ..anchor_guard.grade import hit
from .stream import ARMS

def table(rows):
    out={}
    for name in ARMS:
        result=np.vstack([r[name] for r in rows])
        counters=Counter()
        for r in rows:counters.update(episodes(hit(r[name])))
        metric=m.stats([r[name] for r in rows])
        if name=='fixed':base=result
        mask=~hit(base)&hit(result)
        lose=hit(base)&~hit(result)
        out[name]=dict(metrics=metric,episodes=dict(counters),gain=int(sum(mask)),loss=int(sum(lose)))
    return out

def evaluate(sites,data,name):
    records=[]
    for f,t,items in data:
        y=m.src.label(f)
        records.append({k:m.score(t,v[0],y) for k,v in items.items()})
    overall=table(records)
    by={s:table([r for k,r in zip(sites,records) if k==s]) for s in sorted(set(sites))}
    return dict(overall=overall,by_site=by,field=False,independent=False)
