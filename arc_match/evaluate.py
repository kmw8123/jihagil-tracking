"""All causal screens are complete before the marker files are opened."""
from collections import Counter,defaultdict
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from history_rank import estimator as est
from segment_motion import evaluation as prior
from route_transfer import coverage,site17
from . import check,save,read,stamp,MODES,trace,fit,online,diagnose

ev=prior.ev


def version(mode,key):
    names=('evaluate.py online.py diagnose.py weights-'+key+'.json fit-'+key+'.json '
           '../segment_motion/evaluation.py ../segment_motion/prepare.py ../segment_motion/streams.json '
           '../future_risk/diagnose.py ../future_risk/result-'+mode+'.json '
           '../route_transfer/coverage.py ../route_transfer/site17.py ../tracking/train.py '
           '../route_transfer/evaluate.py ../tracking/evaluate.py ../paired/score.py '
           '../recorder_channels/evaluate.py ../signal_match/score.py')
    if mode!='research':
        names+=' ../segment_motion/cache.py ../segment_motion/input-'+mode+'.json'
    return fit.version()|stamp(names)


def replay(mode,models):
    outside=mode=='external'
    ready=site17.ready if outside else fit.sv.rt.p.ready
    source=ready()
    maps={}
    coverage_index={}
    sizes={}
    requests=defaultdict(Counter)
    counts=Counter()
    records=[]
    for s,i,a,view,old,origin in prior.inputs(mode):
        if s not in maps:
            rows=site17.training(s,source) if outside else fit.sv.rt.p.train(s,source)
            atlas=trace.Atlas([trace.encode(w) for w in rows])
            maps[s]=atlas,origin
            coverage_index[s]=coverage.Coverage(rows,origin)
            sizes[s]=dict(train=len(rows),anchors=len(atlas.z),indexes=len(atlas.index))
            print(mode,s,sizes[s],flush=True)
        atlas,first=maps[s]
        np.testing.assert_array_equal(first,origin)
        n=len(old)
        def run(cut):
            return online.predict(atlas,a,view,old,mode!='phone',models,cut)
        result,bank=run(n)
        for cut in (n//2,n//2+1):
            early,short=run(cut)
            for name,c in early.items():
                for key in ('screen','point','gain','col'):
                    np.testing.assert_array_equal(c[key],result[name][key][:cut])
            for k,x in short.items():
                np.testing.assert_array_equal(x,bank[k][:cut])
            counts.update(cuts=1)
        paths=dict(previous=old)
        for k,c in result.items():
            paths[k]=c['screen']
            use=c['gain']>=.1
            requests[k].update(active=c['active'],potential=int(use.sum()),
                                extra=int((use&(c['col']>=online.ft.BASE)).sum()))
        _,begin=est.segments(a['s'],view,a['v'])
        counts.update(walks=1,ticks=n,directed=int(bank['valid'][:,online.ft.BASE:].any(1).sum()))
        records.append((s,i,a['t'],origin,paths,bank,a['v'],begin))
    check(ready()==source,'Map source changed')
    return records,coverage_index,sizes,requests,counts


def grade(mode,records,index):
    routes={}
    ids=[]
    motion=defaultdict(Counter)
    tables=defaultdict(list)
    masks=defaultdict(list)
    detail=defaultdict(lambda:defaultdict(Counter))
    for s,i,t,origin,paths,bank,v,begin in records:
        y=ev.truth(s,i)
        way=ev.points(y)
        ids.extend([routes.setdefault((s,min(way,way[::-1])),len(routes))]*(len(y)-1))
        changed=np.diff(y[:,3])!=0
        multi=np.full(len(changed),changed.any())
        adjacent=index[s].classify(y)['adjacent']
        for key,mask in dict(all=np.ones(len(multi),bool),multi=multi,single=~multi,
                        changed=changed,adjacent=adjacent,other=~adjacent).items():
            masks[key].append(mask)
        scores={}
        for k,p in paths.items():
            motion[k].update(ev.motion(paths['previous'],p))
            scores[k]=ev.evaluate(t,p,y,origin)
            tables[k].append(scores[k])
        diagnose.analyze(detail,t,origin,y,paths['previous'],bank,v,begin,scores['previous'],scores)
    joint={k:np.vstack(rows) for k,rows in tables.items()}
    result={}
    for key,pieces in masks.items():
        mask=np.concatenate(pieces)
        if not mask.any():
            continue
        g=np.unique(np.asarray(ids)[mask],return_inverse=True)[1]
        scores={k:ev.tables(a[mask]) for k,a in joint.items()}
        delta={k:ev.paired(joint['previous'][mask],joint[k][mask],g) for k in online.NAMES}
        ablate={k:ev.paired(joint[k][mask],joint['arc'][mask],g) for k in ('plain','masked')}
        result[key]=dict(scores=scores,delta=delta,ablate=ablate,routes=len(set(g)))
    ref=read('../future_risk/result-'+mode)['groups']
    for k in ref:
        check(result[k]['scores']['previous']==ref[k]['scores']['previous']
              and result[k]['routes']==ref[k]['routes'],'Control changed')
    print(mode,[(k,g['pass3'],g['pass5'],result['multi']['scores'][k]['pass5'],
                 g['p90_m'],motion[k]['reverse']) for k,g in result['all']['scores'].items()],flush=True)
    return dict(groups=result,opportunity=detail,motion=motion)


def main(mode):
    check(mode in MODES,'Unknown condition')
    key='phone' if mode=='phone' else 'research'
    src=version(mode,key)
    records,index,sizes,requests,counts=replay(mode,fit.load(key))
    report=grade(mode,records,index)
    check(src==stamp(' '.join(src)),'Input changed')
    save('result-'+mode,dict(source=src,mode=mode,primary='arc',sizes=sizes,
                              requests=requests,counts=counts,**report))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
