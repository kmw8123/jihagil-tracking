"""Fit ten survey models, holding each training session out of its proposal."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from survey_reverse import train as rt,replay as rp
from survey_mix import survey as sv
from . import HERE,LOCAL,check,stamp,digest,save,read,SITES

wp=rt.graph
learn=rt.learn


def version():
    return stamp('PLAN.md __init__.py train.py ../survey_mix/survey.py ../survey_mix/survey.json '
        '../survey_reverse/train.py ../survey_reverse/replay.py ../walk_graph/filter.py '
        '../history_rank/survey.py ../moving_grid/generate.py ../walk_graph/predict.py '
        '../walk_graph/learn.py ../motion_radius/learn.py ../station_radius/network.py '
        '../sequence_match/samples.py ../signal_sequence/history.py ../signal_sequence/prepare.py')


def store(name,values):
    f=LOCAL/name
    if f.exists():
        with np.load(f,allow_pickle=False) as d:
            check(set(d)==set(values),'Schema changed')
            for k,v in values.items():
                np.testing.assert_array_equal(v,d[k])
    else:
        with f.open('xb') as out:
            np.savez_compressed(out,**values)
    return digest(f)


def process(s):
    with threadpool_limits(limits=1):
        rows=sv.rt.p.train(s,sv.rt.p.ready())
        sessions=sv.ready()
        routes=sv.sv.ready()['files']
        pool=[sv.load(s,i,sessions) for i in range(len(rows))]
        folds=np.array([int(a['fold'])%2 for a in pool])
        check(set(folds)=={0,1},'Both groups required')
        idx={}
        stats=Counter()
        for j in (0,1):
            refs=[w for i,w in enumerate(rows) if folds[i]!=j]
            keys=learn.h.channels(refs)
            x,labels,grid,y,_=learn.assemble(refs,keys,'research')
            net,flipped=rt.train(x,rt.mirror(refs,keys),y,labels)
            net.update(grid)
            cells,_=wp.learn.fit(refs)
            np.testing.assert_array_equal(cells['points'],grid['points'])
            atlas=wp.transition.Map(cells,net)
            key=f'net-{s}-{j}.npz'
            idx[key]=store(key,net)
            stats.update(nets=1,samples=len(x),flipped=flipped,reference=len(refs))
            cuts=0
            for i,w in enumerate(rows):
                if folds[i]!=j:
                    continue
                alt=pool[i]
                old=sv.sv.load(s,i,routes)
                for field in ('t','v'):
                    for q in (alt,old):
                        np.testing.assert_array_equal(q[field],w[field])
                a=dict(t=alt['t'],v=alt['v'],base=alt['research_view'])
                sensor=wp.g.inputs(w,'research')
                prob,fresh=wp.score_stream(sensor,a,net,'research',keys)
                screen,raw,quality=rp.run(atlas,prob,a,fresh)
                if not cuts:
                    n=len(screen)//2
                    early=rp.run(atlas,prob[:n],{k:v[:n] for k,v in a.items()},fresh[:n])
                    for part,full in zip(early,(screen,raw,quality),strict=True):
                        np.testing.assert_allclose(part,full[:n],atol=1.e-7,rtol=0.,equal_nan=True)
                    cuts+=1
                name=f'{s}-{i}.npz'
                idx[name]=store(name,a|dict(raw=raw,quality=quality,route=old['research_view'],
                                             phone=old['phone_view'],fold=j))
                stats.update(walks=1,ticks=len(raw),marks=len(w['mark'])-1)
            stats.update(cuts=cuts)
            print(s,j,dict(stats),flush=True)
        return stats,idx


def main():
    src=version()
    LOCAL.mkdir(exist_ok=True,parents=True)
    check(not LOCAL.is_symlink() and not LOCAL.resolve().is_relative_to(HERE.parent),'Public outputs')
    idx={}
    sites={}
    order=sorted(SITES,key=lambda s:-sv.rt.p.N[s])
    with ProcessPoolExecutor(max_workers=2) as pool:
        for s,(stats,files) in zip(order,pool.map(process,order),strict=True):
            sites[s]=stats
            idx.update(files)
    total=sum(sites.values(),Counter())
    check(total['walks']==total['reference']==311 and total['ticks']==139021 and
          total['marks']==4032 and total['cuts']==10 and len(idx)==321 and src==version(),'Totals')
    f=LOCAL/'index.json'
    if f.exists():
        check(json.loads(f.read_text('utf8'))==idx,'Private index changed')
    else:
        f.write_text(json.dumps(idx,sort_keys=True),'utf8')
    save('train',dict(source=src,sites=sites,total=total,index=digest(f)))
    print(dict(total))


def ready():
    d=read('train')
    f=LOCAL/'index.json'
    check(d['source']==version() and d['index']==digest(f),'Stale data')
    return json.loads(f.read_text('utf8'))


def load(s,i,idx):
    f=LOCAL/f'{s}-{i}.npz'
    check(s in SITES and f.name in idx and digest(f)==idx[f.name],'Training cache')
    with np.load(f,allow_pickle=False) as d:
        return dict(d)


if __name__=='__main__':
    main()
