"""Freeze both development streams before any coverage or scoring procedure."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from radio_shadow import streams as st,display,predict as prior,live_check
from magnetic_visits import stability
from magnetic_visits.replay import OUT as MAG,sha,base,rec,baseline
from . import field,policy,train,site17
from .train import HERE,OUT,p,dump,digest,jsonfile

MODES=('research','phone','external')
SITES=tuple(p.YEARS)+site17.SITES


def version():
    return train.version()|train.code('site17.py','infer.py','policy.py','DECISION.md','training.json',
        '../radio_shadow/display.py','../radio_shadow/display.json','../radio_shadow/live.py',
        '../radio_shadow/live_check.py','../radio_shadow/live.json','../transfer17/combined.json',
        '../signal_sequence/early.py')


def path(site,i,key):
    if key=='external' and site in site17.SITES:
        valid=i in range(len(site17.codes(site,'validation')))
    elif key in ('research','phone') and site in p.YEARS:
        valid=i in range(rec.N[site])
    else:
        valid=False
    if not valid:
        raise ValueError('Unregistered split')
    return OUT/f'{site}-{i}-{key}.npz'


def mobile(job,saved,cached):
    year,_,i=job
    a=rec.file(year,i)
    b=MAG/f'{year}-{i}.npz'
    if sha(a)!=saved['files'][a.name] or sha(b)!=cached['files'][b.name]:
        raise ValueError('Changed phone baseline')
    with np.load(a,allow_pickle=False) as f:
        g,o,t=f['both'],f['rotation'],f['t']
    with np.load(b,allow_pickle=False) as f:
        r={k:f[k] for k in ('z','valid','multi','radio')}
    with np.load(baseline.path(job),allow_pickle=False) as f:
        v=f['v']
        np.testing.assert_allclose(g,f['plain'],atol=1.e-6,rtol=0.)
    if r['radio'].any():
        raise ValueError('Unmasked phone')
    screen,_=live_check.live(g,o,v,r)
    return screen,v,t


def trials(site,manifest,files):
    if site in site17.SITES:
        for i,(code,w) in enumerate(site17.validation(site,manifest)):
            yield i,'external',w,w['s'],w['v'],w['origin']
        return
    controls=st.ready()
    pred=prior.frozen()
    saved=base.read_cache()
    mag=jsonfile(MAG/'outputs.json')
    if mag['source']!=stability.signature()['prior']:
        raise ValueError('Visit model changed')
    for i in range(rec.N[site]):
        job=site,'validation',i
        w=p.load(job,files)
        if 'mark' in w or 'z' in w:
            raise ValueError('Label in query')
        ref=st.get(job,controls)
        d=display.read(ref,prior.get(job,pred))
        s=display.choose(ref['full'],ref['full_v'],d)[0]['gentle']
        np.testing.assert_array_equal(w['t'],ref['t'])
        yield i,'research',w,s,ref['full_v'],ref['origin']
        s,v,t=mobile(job,saved,mag)
        np.testing.assert_allclose(t,w['t'],atol=1.e-7,rtol=0.)
        yield i,'phone',w,s,v,ref['origin']


def rank(w,v,f,atlas,models,radio):
    q=field.profile(w,v,f,atlas[0],radio)
    if not radio and (q['wifi'].any() or q['ble'].any()):
        raise ValueError('Unmasked receiver')
    shape=len(q['tick']),field.KEEP
    out=dict(z=np.zeros(shape,complex),score=np.zeros(shape,'f4'),strength=np.zeros(shape,'f4'))
    model=models['joint' if radio else 'motion']
    for ids,z,ok,x in field.batches(q,atlas[1]):
        j,k=np.nonzero(ok)
        if not len(j):
            continue
        out['z'][ids[j],k]=z[j,k]
        out['strength'][ids[j],k]=x[j,k,0]
        out['score'][ids[j],k]=model.predict(x[j,k]).clip(0.,1.)
    return out


def truncate(w,n):
    keep=w['time']<=w['t'][n-1]
    return {k:w[k][keep] for k in field.h.PACKET}|{k:w[k][:n] for k in ('t','mag','valid')}


def one(site):
    with threadpool_limits(limits=1):
        files=p.ready()
        ext=site17.ready()
        meta,models=train.ready()
        rows=site17.training(site,ext) if site in site17.SITES else p.train(site,files)
        atlas=field.build(rows)
        counts=Counter(references=len(rows),cells=sum(a.n for a in atlas[1].values()))
        saved={}
        for i,key,w,s,v,origin in trials(site,ext,files):
            dest=path(site,i,key)
            radio=key!='phone'
            values=rank(w,v,s[:,2],atlas,models,radio)
            cut=len(v)//2
            short=rank(truncate(w,cut),v[:cut],s[:cut,2],atlas,models,radio)
            for k,a in short.items():
                np.testing.assert_allclose(a,values[k][:(cut+1)//2],rtol=0.,atol=1.e-6)
            np.savez(dest,t=w['t'],origin=origin,s=s,v=v,**values)
            saved[dest.name]=digest(dest)
            counts.update(checks=1,ticks=len(v))
        print(site,dict(counts),flush=True)
        return saved,counts


def main():
    src=version()
    ext=site17.ready()
    sig,models=train.ready()
    saved,stats={},{}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for site,(files,counts) in zip(SITES,pool.map(one,SITES),strict=True):
            saved.update(files)
            stats[site]=counts
    if len(saved)!=135 or sig!=train.ready()[0] or ext!=site17.ready() or src!=version():
        raise ValueError('Input or coverage changed')
    dump(HERE/'inputs.json',dict(source=src,counts=stats,external=ext['counts'],archive=ext['archive']))
    dump(OUT/'forecasts.json',dict(files=saved,summary=digest(HERE/'inputs.json')))


def frozen():
    data=jsonfile(OUT/'forecasts.json')
    if (data['summary']!=digest(HERE/'inputs.json') or version()!=jsonfile(HERE/'inputs.json')['source']
            or len(data['files'])!=135):
        raise ValueError('Rebuild candidate forecasts')
    return data['files']


def get(site,i,key,files):
    dest=path(site,i,key)
    if digest(dest)!=files[dest.name]:
        raise ValueError('Changed forecast')
    with np.load(dest,allow_pickle=False) as f:
        return dict(f)


if __name__=='__main__':
    main()
