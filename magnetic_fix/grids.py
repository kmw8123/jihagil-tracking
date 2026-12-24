"""Produce a separate motion-only magnetic stream with identical map/ranker construction."""
from collections import Counter
import json,time,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits
from matched_prior import session as u
from radio_shadow import streams as st
from . import HERE,LOCAL,SITES,digest,check,read,stamp,save

p=u.sv.rt.p


def version(split):
    check(split in ('train','dev'),'Bad split')
    extra=' ../radio_shadow/streams.py ../reception_path/screens.json' if split=='dev' else ''
    return stamp('PLAN.md __init__.py grids.py ../matched_prior/session.py ../matched_prior/session.json '
                 '../matched_prior/fixed.py'+extra)|{'../matched_prior/'+k:v for k,v in u.version().items()}


def run(t,mag,valid,v,floor,atlas,model):
    clean=u.empty(dict(t=t,mag=mag,valid=valid))
    scores=u.sv.infer.rank(clean,v,floor,atlas,model,False)
    return dict(t=t,v=v,floor=floor,z=scores['z'],q=scores['score'])


def assemble(ref):
    atlas=u.sv.rt.field.build(ref)
    check(not any(len(x) for x in atlas[0]) and all(not a.any() for b in atlas[1].values()
          for a in b.radio.values()),'Unexpected radio channels')
    return atlas


def worker(job):
    site,split=job
    start=time.monotonic()
    signals=p.ready()
    folds=u.survey.ready()
    keys=u.sv.ready()['files'] if split=='train' else st.ready()
    model,count=u.train(site,u.banks.ready())
    reference,labels=zip(*(u.load(site,i,signals,folds) for i in range(p.N[site])))
    stats=Counter(fit=count)
    files={}
    def query(i,w,v,level,atlas,cut):
        values=[w['t'],w['mag'],w['valid'],v,level]
        d=run(*values,atlas,model)
        if cut:
            k=len(v)//2
            early=run(*(x[:k] for x in values),atlas,model)
            for name,x in early.items():
                np.testing.assert_allclose(x,d[name][:len(x)],atol=1.e-6,rtol=0.,equal_nan=True)
        target=LOCAL/split/(site+'-'+str(i)+'.npz')
        check(target.name not in files,'Repeated query')
        if target.exists():
            with np.load(target,allow_pickle=False) as a:
                check(set(a.files)==set(d),'Changed keys')
                for name,x in d.items():
                    np.testing.assert_array_equal(x,a[name])
        else:
            with target.open('xb') as out:
                np.savez_compressed(out,**d)
        files[target.name]=digest(target)
        stats.update(walks=1,ticks=len(v),cuts=int(cut),cells=int((d['q']>0).sum()))
    if split=='train':
        for selected,test in u.groups(labels):
            atlas=assemble([reference[i] for i in selected])
            for i in test:
                w=reference[i]
                h=u.f.get(site,i,keys)
                for k in ('t','v'):
                    np.testing.assert_array_equal(h[k],w[k])
                query(i,w,w['v'],h['phone_s'][:,2],atlas,i==test[0])
            print(site,split,stats['walks'],round(time.monotonic()-start,1),flush=True)
    else:
        atlas=assemble(reference)
        for i in range(u.sv.infer.rec.N[site]):
            rec=site,'validation',i
            x=st.get(rec,keys)
            path=p.path(rec)
            check(digest(path)==signals[path.name],'Changed development stream')
            with np.load(path,allow_pickle=False) as a:
                w={key:a[key] for key in ('t','mag','valid')}
            np.testing.assert_array_equal(x['t'],w['t'])
            query(i,w,x['none_v'],x['none'][:,2],atlas,i==0)
        print(site,split,stats['walks'],round(time.monotonic()-start,1),flush=True)
    return site,stats,files


def task(job):
    with threadpool_limits(limits=1):
        return worker(job)


def main(split):
    src=version(split)
    folder=LOCAL/split
    folder.mkdir(parents=True,exist_ok=True)
    check(not folder.is_symlink() and not folder.resolve().is_relative_to(HERE.parent),'Local storage')
    meta={}
    files={}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for site,stats,local in pool.map(task,[(s,split) for s in ('2022','2020','2025','2019','2018')]):
            meta[site]=stats
            files.update(local)
    total=sum(meta.values(),Counter())
    check((total['walks'],total['ticks'],total['cuts'])==((311,139021,20) if split=='train'
          else (63,56533,5)) and src==version(split),'Missing or changed data')
    index=folder/'index.json'
    if index.exists():
        check(json.loads(index.read_text('utf8'))==files,'Changed local cache')
    else:
        with index.open('x',encoding='utf8',newline='\n') as out:
            json.dump(files,out,sort_keys=True)
    save(split,dict(source=src,index=digest(index),sites=meta,total=total))
    print(split,dict(total),flush=True)


def walks(split):
    doc=read(split)
    index=LOCAL/split/'index.json'
    check(doc['source']==version(split) and doc['index']==digest(index),'Changed inputs')
    files=json.loads(index.read_text('utf8'))
    for site in SITES:
        for i in range(doc['sites'][site]['walks']):
            path=index.parent/(site+'-'+str(i)+'.npz')
            check(digest(path)==files[path.name],'Changed grid')
            with np.load(path,allow_pickle=False) as d:
                yield site,i,dict(d)


if __name__=='__main__':
    main(sys.argv[1])
