"""Freeze estimates for the three sensor schedules before reading development labels."""
from collections import Counter
import hashlib,json
import numpy as np
from threadpoolctl import threadpool_limits
from moving_grid import timed
from route_transfer.infer import truncate
from . import signals as s,replay as r,controller,LOCAL,HERE,SITES,stamp,read,save,check,digest

CASES=('mag','timed','full')


def version():
    return s.version()|r.version()|stamp('predict.py controller.py masked.json trained.json ../walk_graph/live-timed.json '
            '../moving_grid/timed.py ../route_transfer/infer.py ../signal_match/extract.py')


def evidence(w,keys,model,kind,levels):
    x,ok=s.inputs(w,keys,kind)
    target=np.zeros((len(x),len(levels)))
    if model is not None and ok.any():
        check(np.isin(model.classes_,levels).all(),'Missing floor on map')
        target[np.ix_(ok,np.searchsorted(levels,model.classes_))]=model.predict_proba(x[ok])
    return target


def packets(w,arrivals,start,prior,levels,model):
    check(not {'mark','POSI','z','f','v'}&set(w),'Training input in query')
    x=timed.select(w,arrivals)[0]
    m=evidence(w,model['keys'],model['mag'],'mag',levels)
    radio={k:evidence(raw,model['keys'],model['radio'],'radio',levels)
           for k,raw in [('full',w),('timed',x)]}
    radio['mag']=np.zeros_like(m)
    out={}
    counter=Counter(walks=1,ticks=len(m),mag=int((m.sum(1)>0).sum()))
    for case in CASES:
        est=controller.Storey(levels,start)
        tape=radio[case]
        out[case]=np.array([est.update(f,a if a.any() else None,b if b.any() else None)
                           for f,a,b in zip(prior,m,tape,strict=True)])
        if case!='mag':
            counter[case]=int((tape.sum(1)>0).sum())
    return out,counter


def path(site,i):
    return LOCAL/'storeys'/r.file(site,i).name


def ready():
    doc=read('storeys')
    f=LOCAL/'storeys'/'index.json'
    check(doc['source']==version() and doc['index']==digest(f),'Changed storeys')
    return json.loads(f.read_text('utf8'))


def load(site,i,manifest):
    f=path(site,i)
    check(digest(f)==manifest[f.name],'Changed classification')
    with np.load(f,allow_pickle=False) as a:
        return dict(a)


def main():
    src=version()
    sensors=s.p.ready()
    prior=r.ready()
    check(not (HERE/'storeys.json').exists(),'Existing predictions')
    (LOCAL/'storeys').mkdir(exist_ok=False)
    index={}
    clock=hashlib.sha256()
    total=Counter()
    sites={}
    for site in SITES:
        model=s.load(site)
        levels=np.unique(r.rec.geo(site)[0]['levels'])
        local=Counter()
        for i in range(r.rec.N[site]):
            job=site,'validation',i
            a=r.load(site,i,prior)
            with np.load(r.rec.source(site,i),allow_pickle=False) as f:
                start=f['POSI'][0,3]
            raw=s.p.load(job,sensors)
            check(not {'mark','POSI','z','f'}&set(raw),'Training record in query')
            w={key:raw[key] for key in ('t','mag','valid',*s.h.PACKET)}
            np.testing.assert_array_equal(a['t'],w['t'])
            with np.load(s.p.aux.target(job),allow_pickle=False) as f:
                arrivals=f['WIFI'][:,0].copy()
            clock.update(len(arrivals).to_bytes(8,'little'))
            clock.update(arrivals.astype('<f8').tobytes())
            out,c=packets(w,arrivals,start,a['floor'],levels,model)
            n=len(a['t'])//2
            short=truncate(w,n)
            prefix,_=packets(short,arrivals[arrivals<=short['t'][-1]],start,a['floor'][:n],levels,model)
            for k in CASES:
                np.testing.assert_array_equal(out[k][:n],prefix[k])
            f=path(site,i)
            with f.open('xb') as dst:
                np.savez_compressed(dst,**out)
            index[f.name]=digest(f)
            local.update(c)
        sites[site]=local
        total.update(local)
        print(site,local,flush=True)
    check(src==version() and s.p.ready()==sensors and r.ready()==prior and len(index)==total['walks']==63
          and total['ticks']==56533 and read('../walk_graph/live-timed')['clock']==clock.hexdigest(),
          'Input clock or models changed')
    f=LOCAL/'storeys'/'index.json'
    with f.open('x',encoding='utf8') as dst:
        json.dump(index,dst,sort_keys=True)
    save('storeys',dict(source=src,total=total,sites=sites,index=digest(f),clock=clock.hexdigest()))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
