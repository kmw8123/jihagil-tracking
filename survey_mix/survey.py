"""Regenerate all training proxies with disjoint measurement, not disjoint route."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from threadpoolctl import threadpool_limits
from corridor_bank import crossfit as cf
from corridor_bank.controller import steer,smooth
from causal_audit.isolated import isolated
from . import banks,LOCAL,HERE,SITES,stamp,save,digest,read,check

sv=banks.sv
rt=sv.rt


def version():
    return banks.version()|stamp('banks.json survey.py ../slot_signal/train.py ../slot_signal/features.py '
          '../slot_signal/validate.py ../corridor_bank/controller.py ../survey_align/fit.py '
          '../walking_signal/fit.py ../walking_signal/screen.py ../causal_audit/isolated.py '
          '../signal_match/score.py ../route_transfer/infer.py ../route_transfer/online_check.py '
          '../route_transfer/online.py ../stride_field/records.py')


def folds(markers):
    seen=set()
    all_walks=set(range(len(markers)))
    for fold,ref,test in rt.split.sessions(markers):
        r=set(map(int,ref))
        t=set(map(int,test))
        check(r and t and len(r)==len(ref) and len(t)==len(test) and r|t==all_walks
              and not r&t and not seen&t,'Training fold overlap')
        seen.update(t)
        yield fold,sorted(r),sorted(t)
    check(seen==all_walks,'Missing examples')


def signals(rows):
    keys=cf.dictionary([r['pack'] for r in rows])
    def radio(r):
        return cf.context(cf.events(r['pack'],r['t'],keys))
    x,z,w=[np.concatenate([r[k][r['g']] for r in rows]) for k in ('x','z','w')]
    pts,y=cf.bins(z,w)
    anon=cf.classifier(x,y,w,17113)
    encoded=[radio(r) for r in rows]
    f,take=[np.concatenate([p[k][r['g']] for p,r in zip(encoded,rows,strict=True)]) for k in (0,1)]
    mobile=cf.classifier(cf.mix(x[take],f[take],'full'),y[take],w[take],71041) if take.any() else None
    def predict(x,ok,pack,t):
        proba=cf.probability(anon,x,ok,len(pts))
        if mobile is not None:
            features,active=radio(dict(pack=pack,t=t))
            p=cf.probability(mobile,cf.mix(x,features,'full'),active,len(pts))
            proba=cf.combine(proba,p,active,.5)
        return pts,proba.astype('f4').astype(float)
    return predict


def path(s,i):
    check(s in SITES and type(i) is int and 0<=i<rt.p.N[s],'Training only')
    return LOCAL/f'{s}-{i}.npz'


def trace(s,i,features,predict,atlas,model,w,manifest,cut):
    d=rt.p.get((s,'train',i),manifest)
    np.testing.assert_array_equal(d['t'],w['t'])
    np.testing.assert_array_equal(d['active'],w['v'])
    np.testing.assert_array_equal(features['t'],w['t'])
    # Only the reference set contributes positions, selected IDs and classes.
    pts,q=predict(*(features[k] for k in ('x','ok','pack','t')))
    raw={k:d[k] for k in ('t','ref','prior','start')}
    raw.update(v=w['v'])
    goal=isolated(raw,pts,q)
    screen=smooth(raw,steer(raw,goal,'adaptive'))
    query=sv.infer.truncate(w,len(w['t']))
    query['v']=w['v']
    out=sv.stream(query,screen,atlas,model,'research')
    if cut:
        n=len(screen)//2
        raw0={k:(a[:n] if k in ('t','v','prior') else a) for k,a in raw.items()}
        early=isolated(raw0,pts,q[:n])
        a=smooth(raw0,steer(raw0,early,'adaptive'))
        truncated=sv.infer.truncate(w,n)
        truncated['v']=w['v'][:n]
        check0=sv.stream(truncated,a,atlas,model,'research')
        for k,b in check0.items():
            np.testing.assert_allclose(b,out[k][:len(b)],rtol=0.,atol=1.e-6,equal_nan=True)
    return dict(t=w['t'],v=w['v'],**out)


def process(site):
    with threadpool_limits(limits=1):
        hashes=banks.ready()
        model,_=sv.calibrate(site,hashes)
        files=rt.p.ready()
        manifest=rt.p.manifest()
        data=rt.p.train(site,files)
        import hashlib
        marks=[w['mark'] for w in data]
        # Different indexes alone would not rule out duplicate sensor arrays.
        check(len({hashlib.sha256(b''.join(w[k].tobytes() for k in ('v','mag','db'))).digest()
                   for w in data})==len(data),'Duplicate walks')
        for w,y in zip(data,cf.train_fixes(site),strict=True):
            np.testing.assert_array_equal(w['mark'],y)
        features=cf.examples(site,marks)
        stats=Counter()
        idx={}
        for k,ref,test in folds(marks):
            atlas=rt.field.build([data[i] for i in ref])
            predict=signals([features[i] for i in ref])
            known={z for i in ref for z in cf.seq(marks[i])}
            paths={cf.undirected(cf.seq(marks[i])) for i in ref}
            for i in test:
                history=trace(site,i,features[i],predict,atlas,model,data[i],manifest,i==test[0])
                f=path(site,i)
                with f.open('xb') as fd:
                    np.savez(fd,fold=k,**history)
                idx[f.name]=digest(f)
                track=cf.seq(marks[i])
                stats.update(walks=1,marks=len(track)-1,ticks=len(history['t']),cuts=int(i==test[0]),
                             known=sum(x in known for x in track[1:]),repeated=int(cf.undirected(track) in paths))
            print(site,k+1,stats['walks'],flush=True)
        check(files==rt.p.ready() and manifest==rt.p.manifest() and hashes==banks.ready(),'Changed inputs')
    return stats,idx


def ready():
    m=read('survey')
    f=LOCAL/'index.json'
    check(m['source']==version() and m['index']==digest(f),'Changed survey')
    return json.loads(f.read_text('utf8'))


def load(s,i,idx):
    f=path(s,i)
    check(idx[f.name]==digest(f),'Edited history')
    with np.load(f,allow_pickle=False) as d:
        return dict(d)


def main():
    src=version()
    check(not LOCAL.exists() and not LOCAL.resolve().is_relative_to(HERE.parent)
          and not (HERE/'survey.json').exists(),'Existing or public destination')
    LOCAL.mkdir()
    index={}
    sites={}
    with ProcessPoolExecutor(max_workers=3) as pool:
        order=sorted(SITES,key=lambda s:-rt.p.N[s])
        for s,(stats,files) in zip(order,pool.map(process,order),strict=True):
            index.update(files)
            sites[s]=stats
    total=sum(sites.values(),Counter())
    check(total['walks']==len(index)==311 and total['marks']==4032 and total['cuts']==20 and
          total['ticks']==139021 and src==version(),'Missing records')
    f=LOCAL/'index.json'
    with f.open('x',encoding='utf8') as fd:
        json.dump(index,fd,sort_keys=True)
    save('survey',dict(source=src,total=total,sites=sites,index=digest(f)))
    print(total)


if __name__=='__main__':
    main()
