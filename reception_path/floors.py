"""Secondary diagnostics by whole walk. Do not treat repeated routes as new sites."""
from collections import defaultdict,Counter
import numpy as np
from segment_motion import prepare as prev
from . import score as sc,stamp,save,read,SITES,check

ARMS=('none_none','sparse_sparse','none_full','full_full','research')


def version():
    return sc.version()|stamp('scores.json floors.py ../segment_motion/prepare.py ../segment_motion/streams.json '
                               '../history_rank/metrics.json')


def table(records):
    routes={}
    ids=[]
    for rec in records:
        ids.extend([routes.setdefault(rec['route'],len(routes))]*len(rec['values']['research']))
    route=np.array(ids)
    v={a:np.vstack([r['values'][a] for r in records]) for a in ARMS}
    total={}
    for k,x in v.items():
        e=sc.e.stats(x)
        d=np.bincount(route,weights=sc.e.ev.success(x))/np.bincount(route)
        total[k]=dict(n=len(x),floor=e['floor_count'],p3=e['pass3'],p5=e['pass5'],
                      xy=e['wrong_xy_only'],miss=e['missing'],route_pct=round(float(d.mean())*100.,4))
    a,b=v['none_full'],v['full_full']
    both=(a[:,1]==1)&(b[:,1]==1)
    delta=sc.e.ev.success(b).astype(int)-sc.e.ev.success(a).astype(int)
    cells=Counter()
    for label,q in [('both',both),('recovered',b[:,1]>a[:,1]),('lost',b[:,1]<a[:,1]),
                    ('neither',(a[:,1]==0)&(b[:,1]==0))]:
        cells.update({label:int(q.sum()),label+'_gain':int((delta[q]>0).sum()),
                      label+'_loss':int((delta[q]<0).sum())})
    return dict(walks=len(records),routes=len(routes),scores=total,cells=cells,
                paired=sc.e.ev.paired(a,b,route))


def main():
    src=version()
    index=sc.r.ready()
    meta=prev.ready()
    groups=defaultdict(list)
    for s in SITES:
        for i in range(sc.r.infer.rec.N[s]):
            data=sc.r.load(s,i,index)
            old=prev.load(s,i,meta)
            np.testing.assert_allclose(old['t'],data['t'],rtol=0.,atol=1.e-6)
            np.testing.assert_allclose(old['origin'],data['origin'],rtol=0.,atol=1.e-8)
            screens={k:data[k] for k in ARMS[:-1]}
            screens['research']=old['ranked']
            row=sc.e.row(s,i,data['t'],data['origin'],False,screens)
            multi=bool(row['values']['research'][:,2].any())
            for key in ('all','multi' if multi else 'single',s):
                groups[key].append(row)
    result={k:table(v) for k,v in groups.items()}
    check(result['all']['paired']==read('scores')['pairs']['none_full-to-full_full']
          and src==version() and index==sc.r.ready() and meta==prev.ready(),'Changed observations')
    for k,g in result.items():
        print(k,g['walks'],g['routes'],[(d['n'],d['floor'],d['p5'],d['route_pct']) for d in g['scores'].values()],
              g['cells'] if k in ('all','multi','single') else '',flush=True)
    save('floors',dict(source=src,groups=result))


if __name__=='__main__':
    main()
