"""Re-estimate the display, freeze predictions in RAM and score only actual development markers."""
from collections import Counter,defaultdict
import sys
import json
import numpy as np
from threadpoolctl import threadpool_limits
from history_rank import evaluate as baseline
from route_transfer import coverage
from segment_motion import evaluation as previous
from . import fit,portable,SITES,read,save,check,stamp,LOCAL,digest

ev=baseline.ev
est=baseline.est
MODES=('research','phone','external')


def version(mode):
    check(mode in MODES,'Unexpected evaluation set')
    src=fit.version()|stamp('evaluate.py fit.json weights-route.json weights-session.json weights-mixed.json '
        '../history_rank/evaluate.py ../history_rank/metrics.json ../history_rank/stream.py '
        '../segment_motion/prepare.py ../segment_motion/streams.json ../segment_motion/evaluation.py '
        '../route_transfer/evaluate.py ../route_transfer/coverage.py ../tracking/evaluate.py '
        '../paired/score.py ../recorder_channels/evaluate.py')
    if mode!='research':
        src|=stamp('../segment_motion/cache.py ../segment_motion/input-'+mode+'.json')
    return src


def correction(candidates,x,valid,model):
    gains=np.zeros(valid.shape)
    if valid.any():
        gains[valid]=model.predict(x[valid])
    choice=np.argmax(gains,axis=1)
    k=np.arange(len(choice)),choice
    return candidates[k],gains[k]


def screens(mode,w,base,models,n,portable_models=None):
    cut=(n+1)//2
    s=w['s'][:n]
    v=w['v'][:n]
    z=w['z'][:cut]
    q=w['score'][:cut]
    view=base[:n]
    options,x,valid=est.evidence(s,view,v,z,q,mode!='phone',np.arange(n))
    out={}
    counts=Counter()
    for key,model in models.items():
        answer=correction(options,x,valid,model)
        y,count=est.adjust(s,view,v,*answer,*baseline.CASES[baseline.MAIN[mode]])
        out[key]=y
        counts[key]=count
        if portable_models:
            rows=x[valid][::max(1,int(valid.sum())//48)]
            if len(rows):
                np.testing.assert_allclose(portable_models[key].predict(rows),model.predict(rows),rtol=0.,atol=1.e-12)
                counts['portable']+=len(rows)
    return out,counts


def serial(w,view,out):
    # Private 64-bit interchange. Never include marker data, times or real origins.
    v=w['v']
    z=w['z']
    q=w['score']
    inputs=np.column_stack([w['s'],view,v.real,v.imag])
    grid=np.stack([z.real,z.imag,q],axis=2).reshape(len(z),24)
    reference=np.column_stack([out[k] for k in portable.VARIANTS])
    return b''.join(np.ascontiguousarray(x,dtype='<f8').tobytes() for x in (inputs,grid,reference))


def forecast(mode):
    models={k:fit.load(k) for k in portable.VARIANTS}
    light={k:portable.load(k) for k in models}
    rows=[]
    index=[]
    dest=LOCAL/mode
    dest.mkdir(exist_ok=False)
    counts=Counter()
    for s,i,w,view,original,origin in previous.inputs(mode):
        check(not {'mark','POSI','f','truth'}&set(w),'Unexpected label')
        n=len(view)
        out,tally=screens(mode,w,view,models,n,light)
        np.testing.assert_allclose(out['route'],original,rtol=0.,atol=1.e-7,equal_nan=True)
        for h in (n//2,n//2+1):
            prefix,_=screens(mode,w,view,models,h)
            for k in out:
                np.testing.assert_array_equal(prefix[k],out[k][:h])
            counts.update(cuts=1)
        counts.update(tally)
        counts.update(ticks=n,walks=1)
        file=dest/(str(len(rows))+'.bin')
        with file.open('xb') as writer:
            writer.write(serial(w,view,out))
        index.append([n,digest(file)])
        rows.append((s,i,w['t'],origin,dict(base=view,**out)))
        if i==0:
            print(mode,s,flush=True)
    est_size=(9,14739) if mode=='external' else (63,56533)
    check((counts['walks'],counts['ticks'])==est_size,'Incomplete forecasts')
    manifest=dest/'files.json'
    with manifest.open('x',encoding='utf8') as writer:
        json.dump(index,writer)
    return rows,counts,digest(manifest)


def paired(arrays,route,mask):
    _,ids=np.unique(route[mask],return_inverse=True)
    return {k:ev.paired(arrays['route'][mask],arrays[k][mask],ids)
            for k in ('session','mixed')}


def origins(mode):
    if mode=='external':
        index=baseline.infer.site17.ready()
        return {s:baseline.infer.site17.training(s,index) for s in baseline.infer.site17.SITES}
    p=fit.s.rt.p
    files=p.ready()
    return {s:p.train(s,files) for s in SITES}


def grade(mode,rows):
    totals=defaultdict(Counter)
    agg=defaultdict(list)
    routes={}
    ids=[]
    masks=defaultdict(list)
    train=origins(mode)
    banks={}
    for s,i,t,origin,views in rows:
        y=ev.truth(s,i)
        key=ev.points(y)
        ids.extend([routes.setdefault((s,min(key,key[::-1])),len(routes))]*(len(y)-1))
        for k,z in views.items():
            totals[k].update(ev.motion(views['base'],z))
            agg[k].append(ev.evaluate(t,z,y,origin))
        if s not in banks:
            banks[s]=coverage.Coverage(train[s],origin)
        c=banks[s].classify(y)
        diff=np.diff(y[:,3])!=0
        multi=np.full(len(diff),diff.any())
        groups=dict(all=np.ones(len(diff),bool),multi=multi,single=~multi,change=diff,
                    adjacent=c['adjacent'],novel=~c['adjacent'],unseen=c['unseen'],
                    novel_multi=multi&~c['adjacent'])
        if mode!='external':
            groups['hand']=np.full(len(diff),s in ('2018','2019'))
        for name,arr in groups.items():
            masks[name].append(arr)
    arrays={k:np.vstack(a) for k,a in agg.items()}
    route=np.array(ids)
    check(len(ids)==(607 if mode=='external' else 691),'Missing markers')
    result={}
    for label,pieces in masks.items():
        mask=np.concatenate(pieces)
        if not mask.any():
            continue
        result[label]=dict(routes=len(np.unique(route[mask])),
                           scores={k:ev.tables(a[mask]) for k,a in arrays.items()},
                           pairs=paired(arrays,route,mask))
    old=read('../history_rank/metrics')['modes'][mode]
    check(result['all']['scores']['base']==old['scores']['baseline'] and
          result['all']['scores']['route']==old['scores'][old['primary']],'Reference not reproduced')
    for label,g in result.items():
        print(mode,label,[(d['references'],d['pass3'],d['pass5']) for d in g['scores'].values()],flush=True)
    return dict(motion=totals,groups=result)


def main(mode):
    src=version(mode)
    rows,counts,manifest=forecast(mode)
    stats=grade(mode,rows)
    check(src==version(mode),'Sources changed')
    save('result-'+mode,dict(source=src,counts=counts,mode=mode,manifest=manifest,**stats))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
