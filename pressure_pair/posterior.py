"""Track every affected walk again using the map, heading and magnetic history."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import numpy as np
from threadpoolctl import threadpool_limits
from . import propagate as g,filter as bayes,predict as pred,check,digest,HERE,SITES,LOCAL,read,save,stamp
s=pred.s
OUT=LOCAL/'posterior'


def version():
    return g.version('full')|stamp('posterior.py filter.py FILTER.md comparison.json full.json')


@lru_cache(maxsize=1)
def features(site):
    data=s.p.ready()
    train=s.p.train(site,data)
    levels=np.unique(g.rec.geo(site)[0]['levels'])
    matrix,n=bayes.transition(train,levels)
    check(n>0,'Missing training transitions')
    return data,s.load(site),levels,matrix,n


def infer(w,prior,start,model,levels,matrix):
    check(set(w)=={'t','mag','valid',*s.h.PACKET},'Unexpected evidence')
    mag=pred.evidence(w,model['keys'],model['mag'],'mag',levels)
    radio=pred.evidence(w,model['keys'],model['radio'],'radio',levels)
    est=bayes.Posterior(levels,start,matrix)
    track=np.array([est.update(f,a if a.any() else None,b if b.any() else None)
                    for f,a,b in zip(prior,mag,radio,strict=True)])
    return track,mag,radio


def worker(item):
    site,i,sig,old,previous=item
    with threadpool_limits(limits=1):
        files,model,levels,matrix,n=features(site)
        raw=s.p.load((site,'validation',i),files)
        check(not {'f','mark','z','POSI'}&set(raw),'Reference in query')
        w={k:raw[k] for k in ('t','mag','valid',*s.h.PACKET)}
        state=g.r.load(site,i,sig)
        original=g.load('full',site,i,old)
        base=g.d.load(site,i,previous)
        with np.load(g.rec.source(site,i),allow_pickle=False) as d:
            start=d['POSI'][0,3]
        f=state['floor']
        np.testing.assert_array_equal(w['t'],state['t'])
        out=infer(w,f,start,model,levels,matrix)
        half=len(f)//2
        part=infer(pred.truncate(w,half),f[:half],start,model,levels,matrix)
        for a,b in zip(out,part,strict=True):
            np.testing.assert_allclose(a[:half],b,rtol=0.,atol=1.e-10)
        if np.array_equal(out[0],original[:,2]):
            y=original
            replayed=False
        else:
            y,replayed=g.compute(site,i,state,base,out[0],False)
        np.testing.assert_array_equal(y[:,2],out[0])
        path=OUT/g.r.file(site,i).name
        with path.open('xb') as dst:
            np.savez_compressed(dst,view=y)
        if i%6==0:
            print(site,i+1,flush=True)
        return path.name,digest(path),n,Counter(walks=1,ticks=len(f),retracked=int(replayed),
                 switches=int((np.diff(out[0])!=0).sum()),radio=int((out[2].sum(1)>0).sum()),
                 changed=int((out[0]!=original[:,2]).sum()))


def ready():
    doc=read('posterior')
    f=OUT/'index.json'
    check(doc['source']==version() and doc['index']==digest(f),'Stale posterior')
    return json.loads(f.read_text('utf8'))


def load(site,i,sig):
    path=OUT/g.r.file(site,i).name
    check(digest(path)==sig[path.name],'Posterior changed')
    with np.load(path,allow_pickle=False) as f:
        return f['view']


def main():
    src=version()
    sig=g.r.ready()
    old=g.ready('full')
    previous=g.d.ready()
    sensors=s.p.ready()
    check(not (HERE/'posterior.json').exists(),'Existing report')
    OUT.mkdir(exist_ok=False)
    jobs=[(site,i,sig,old,previous) for site in SITES for i in range(g.rec.N[site])]
    total=Counter()
    index={}
    train={}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for job,(k,v,n,c) in zip(jobs,pool.map(worker,jobs),strict=True):
            index[k]=v
            check(train.setdefault(job[0],n)==n,'Training counts')
            total.update(c)
    check(len(index)==total['walks']==63 and total['ticks']==56533 and
          total['radio']==read('storeys')['total']['full'] and src==version() and previous==g.d.ready()
          and sig==g.r.ready() and old==g.ready('full') and sensors==s.p.ready(),'Changed inputs')
    f=OUT/'index.json'
    with f.open('x',encoding='utf8') as dst:
        json.dump(index,dst,sort_keys=True)
    print(total,flush=True)
    save('posterior',dict(source=src,index=digest(f),total=total,transitions=train))


if __name__=='__main__':
    main()
