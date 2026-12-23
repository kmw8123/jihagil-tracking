"""Cross independently frozen upstream and downstream observation schedules."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from threadpoolctl import threadpool_limits
from radio_shadow import streams as st
from route_transfer import infer,online_check
from sequence_match import samples
from . import LOCAL,HERE,SITES,MODES,check,read,save,stamp,digest

p=infer.p


def version():
    return stamp('__init__.py PLAN.md replay.py ../radio_shadow/streams.py ../cross_support/metrics.json '
                 '../route_transfer/field.py ../route_transfer/infer.py ../route_transfer/online.py '
                 '../route_transfer/online_check.py ../route_transfer/training.json ../sequence_match/samples.py '
                 '../signal_sequence/prepare.py ../signal_sequence/history.py ../slot_signal/extract.py')


def sensors(w,mode):
    if mode not in MODES or {'mark','POSI','z'}&set(w):
        raise ValueError('Unrecognized stream')
    keep=w['selected'] if mode=='sparse' else np.full(len(w['time']),mode=='full')
    if mode=='sparse':
        if np.any(w['kind'][keep]!=0) or np.any(np.diff(np.unique(w['time'][keep]))<29.999999):
            raise ValueError('Unexpected reception')
    data={k:w[k] for k in ('t','mag','valid')}
    data.update({k:w[k][keep] for k in samples.h.PACKET})
    return data


def forecast(w,v,level,atlas,models,audit):
    scores=infer.rank(w,v,level,atlas,models,True)
    if audit:
        n=len(v)//2
        early=infer.rank(infer.truncate(w,n),v[:n],level[:n],atlas,models,True)
        for k,val in early.items():
            np.testing.assert_allclose(val,scores[k][:(n+1)//2],rtol=0.,atol=1.e-6)
    return scores


def path(site,i):
    check(site in SITES and type(i) is int and 0<=i<infer.rec.N[site],'Only listed development walks')
    return LOCAL/f'{site}-{i}.npz'


def worker(job):
    site,signal,early=job
    with threadpool_limits(limits=1):
        train=p.train(site,signal)
        atlas=infer.field.build(train)
        keys=atlas[0]
        models=infer.train.ready()[1]
        counts=Counter()
        hashes={}
        for i in range(infer.rec.N[site]):
            rec=(site,'validation',i)
            data=st.get(rec,early)
            w=p.load(rec,signal)
            np.testing.assert_array_equal(w['t'],data['t'])
            fields={k:data[k] for k in ('origin','t')}
            n=len(w['t'])
            counts.update(walks=1,ticks=n)
            unique={}
            probes={}
            for phase in MODES:
                a=sensors(w,phase)
                pulse=np.column_stack([z.max(1)>0 for z in samples.raw(a,keys,'full')])
                if phase=='none':
                    check(not pulse.any() and not len(a['time']),'Radio present')
                fields[phase+'_pulse']=pulse
                counts[phase+'_rx']+=int(pulse.any(1).sum())
                probes[phase]=a
            for first in MODES:
                raw=data[first]
                v=data[first+'_v']
                fields[first]=raw
                fields[first+'_v']=v
                np.testing.assert_array_equal(v,w['v'][st.b.MODES.index(first)])
                check(raw.shape==(n,3) and np.isfinite(raw).all() and np.isfinite(v).all(),'Invalid estimate')
                # Reuse only if every tick of both motion and estimated storey matches.
                identity=(v.tobytes(),raw[:,2].tobytes())
                for second in MODES:
                    source=(identity,second)
                    if source not in unique:
                        unique[source]=forecast(probes[second],v,raw[:,2],atlas,models,i==0)
                        counts.update(rank=1,cuts=int(i==0))
                    scores=unique[source]
                    view,mask=online_check.replay('research',raw,v,scores)
                    np.testing.assert_array_equal(raw[:,2],view[:,2])
                    check(np.isfinite(view).all(),'No fix')
                    label=first+'_'+second
                    fields[label]=view
                    fields[label+'_used']=mask
                    fields[label+'_z']=scores['z']
                    fields[label+'_q']=scores['score']
            dest=path(site,i)
            with dest.open('xb') as f:
                np.savez_compressed(f,**fields)
            hashes[dest.name]=digest(dest)
            if i%5==0:
                print(site,i+1,counts['rank'],flush=True)
    return counts,hashes


def ready():
    doc=read('screens')
    f=LOCAL/'index.json'
    check(doc['source']==version() and doc['index']==digest(f),'Stale forecasts')
    return json.loads(f.read_text('utf8'))


def load(site,i,index):
    filename=path(site,i)
    check(index[filename.name]==digest(filename),'Changed positions')
    with np.load(filename,allow_pickle=False) as d:
        return dict(d)


def main():
    src=version()
    sig=p.ready()
    controls=st.ready()
    check(not (HERE/'screens.json').exists() and not LOCAL.exists(),'Existing output')
    LOCAL.mkdir()
    counts={}
    index={}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for site,(stats,hashes) in zip(SITES,pool.map(worker,[(s,sig,controls) for s in SITES]),strict=True):
            counts[site]=stats
            index.update(hashes)
            print(site,stats,flush=True)
    totals=sum(counts.values(),Counter())
    check(src==version() and controls==st.ready() and sig==p.ready() and len(index)==63
          and totals['walks']==63 and totals['ticks']==56533,'Verification')
    f=LOCAL/'index.json'
    with f.open('x',encoding='utf8') as out:
        json.dump(index,out,sort_keys=True)
    save('screens',dict(source=src,sites=counts,total=totals,index=digest(f)))


if __name__=='__main__':
    main()
