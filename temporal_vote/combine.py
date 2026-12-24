"""Freeze the complete online floor / graph / temporal grid interventions."""
import json
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from level_online import study
from floor_reflow import replay as reflow
from route_transfer import infer
from corridor_posterior import field
from . import replay,fit,controller,LOCAL,check,read,stamp,save,digest

ARMS=('previous','graph','features','time','combined')


def version():
    return replay.version()|stamp('COMBINE.md combine.py ../level_online/model.py ../level_online/study.py '
        '../level_online/fit.py ../level_online/weights.json ../level_online/aggregate.json '
        '../floor_reflow/replay.py ../route_transfer/field.py ../route_transfer/infer.py '
        '../route_transfer/training.json ../walk_graph/filter.py ../moving_grid/generate.py '
        '../survey_reverse/replay.py ../survey_reverse/fusion.py ../motion_radius/learn.py')


def grid(w,v,levels,atlas,models):
    n=len(v)//2
    def run(k):
        sensor=infer.truncate(w,k)
        return infer.rank(sensor,v[:k],levels[:k],atlas,models,True)
    full=run(len(v))
    for key,a in run(n).items():
        np.testing.assert_allclose(a,full[key][:(n+1)//2],rtol=0.,atol=1.e-6)
    return {key:full[key] for key in ('score','z')}


def adjust(d,m):
    votes=controller.choose(d,{'time':m})
    return controller.apply(d,votes['time'])


def predict(a,base,radio,model):
    floors=base[:,2]
    n=len(base)//2
    out=dict(previous=base,graph=a['graph'],features=a['features'])
    for key,source in [('time',base),('combined',a['features'])]:
        d=dict(base=source,v=a['v'],reference=floors,**radio)
        out[key]=adjust(d,model)
        early=adjust(field.stream(d,n),model)
        np.testing.assert_allclose(out[key][:n],early,atol=1.e-7,rtol=0.,equal_nan=True)
    for r in out.values():
        np.testing.assert_array_equal(r[:,2],floors)
        np.testing.assert_array_equal(r[0],base[0])
        np.testing.assert_array_equal(np.isfinite(r),np.isfinite(base))
        valid=np.flatnonzero(np.isfinite(r).all(1))
        speed=abs(np.diff(field.coords(r[valid])))/np.diff(valid)
        check(speed.max()<=1.50001,'Speed violation')
    return out


def filename(s,i):
    return LOCAL/f'combine-{s}-{i}.npz'


def main():
    src=version()
    study.verify(read('../level_online/aggregate'))
    rows,meta=study.prepare()
    check(meta==read('../level_online/aggregate')['coverage'],'Online activity')
    frozen={(s,i):(d,v['online']) for s,i,d,v in rows}
    levels={k:b[:,2] for k,(_,b) in frozen.items()}
    changed=Counter()
    idx={}
    sig=study.site.ready()
    _,models=infer.train.ready()
    net=fit.load()['time']
    building=None
    for s,i,a in reflow.redirect(levels):
        d,base=frozen.pop((s,i))
        np.testing.assert_array_equal(a['t'],d['t'])
        np.testing.assert_allclose(a['origin'],d['origin'],atol=1.e-7,rtol=0.)
        w=study.site.load(s,study.site.codes(s,'validation')[i],sig)
        check(not {'mark','z','POSI'}&set(w),'Private query labels')
        np.testing.assert_allclose(w['v'],a['v'],atol=1.e-6,rtol=0.)
        if s!=building:
            atlas=infer.field.build(study.site.training(s,sig))
            building=s
        radio=grid(w,a['v'],base[:,2],atlas,models)
        out=predict(a,base,radio,net)
        changes=np.isfinite(base[:,2])&(base[:,2]!=w['s'][:,2])
        changed.update(walks=1,ticks=len(base),revised=int(changes.sum()),prefix=1,
                     missing=int((~np.isfinite(base[:,2])).sum()))
        payload=dict(t=a['t'],origin=a['origin'],**out)
        f=filename(s,i)
        if f.exists():
            with np.load(f,allow_pickle=False) as prev:
                for k,v in payload.items():
                    np.testing.assert_array_equal(v,prev[k])
        else:
            with f.open('xb') as fd:
                np.savez(fd,**payload)
        idx[f.name]=digest(f)
        print(s,i,changed['ticks'],flush=True)
    check(not frozen and len(idx)==9 and version()==src,'Coverage')
    f=LOCAL/'combined.json'
    if f.exists():
        check(json.loads(f.read_text('utf8'))==idx,'Changed results')
    else:
        f.write_text(json.dumps(idx,sort_keys=True),'utf8')
    save('joint-freeze',dict(source=src,totals=changed,index=digest(f)))


def frozen():
    d=read('joint-freeze')
    f=LOCAL/'combined.json'
    check(d['source']==version() and d['index']==digest(f),'Stale combination')
    idx=json.loads(f.read_text('utf8'))
    for s in study.site.SITES:
        for i in range(len(study.site.codes(s,'validation'))):
            f=filename(s,i)
            check(digest(f)==idx[f.name],'Different trajectory')
            with np.load(f,allow_pickle=False) as a:
                yield s,i,dict(t=a['t'],origin=a['origin'],base=a['previous']),{k:a[k] for k in ARMS}


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
