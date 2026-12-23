"""Re-track after a storey change. Preserve the masked stride and receive times."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json,sys
import numpy as np
from threadpoolctl import threadpool_limits
from . import replay as r,display as d,read,save,stamp,digest,check,LOCAL,HERE,SITES
rec=r.rec
OPTIONS=('restored','mag','timed','full')


def version(kind):
    check(kind in OPTIONS,'Unregistered procedure')
    sig=d.version()|stamp('propagate.py display.json')
    if kind!='restored':
        from . import predict
        sig|=predict.version()|stamp('storeys.json')
    return sig


def particle(start,state,level,g,links,atlas,ahrs,step):
    b,alt=[a|dict(floor=level) for a in state]
    def path(q):
        return rec.locate(q,g,links,start[3],atlas=atlas,**rec.xy_options())[0]
    u=path(b)
    if len(ahrs):
        v=path(alt)
        u=rec.fuse(u,v,rec.infer(rec.feats(u,v,b,alt,g),rec.weights()))
    return rec.stable(u,b['t'],start[0],b['ref'],step)


def compute(site,i,raw,base,level,check_control):
    check(level.shape==raw['t'].shape and np.isfinite(level).all(),'Missing level')
    start,data=rec.record(site,i)
    masked=r.without_pressure(data)
    g,links=rec.geo(site)
    check(np.isin(level,g['levels']).all(),'Unknown level')
    if not check_control and np.array_equal(level,raw['floor']):
        return base.copy(),False
    atlas=rec.atlas(site)
    payload={'floor':level,'t':raw['t'],'v':raw['v']}
    for key in ('both','rotation'):
        sensors,a=rec.sensors(masked,key=='both',True)
        o=rec.encode(sensors,start[0])
        np.testing.assert_array_equal(o['t'],raw['t'])
        b=rec.channels(sensors,o,start,g,a)
        alt=rec.variants(o,b,a)[0]['direct']
        v=.5*alt['old']*alt['gyro']*np.exp(1j*np.angle(alt['az']))
        np.testing.assert_array_equal(v,raw['v'])
        def track(f):
            return particle(start,(b,alt),f,g,links,atlas,a,v)
        if check_control:
            np.testing.assert_allclose(track(raw['floor']),raw[key],rtol=0.,atol=1.e-6)
        payload[key]=track(level)
    view=d.project(site,i,payload)
    if np.array_equal(level,raw['floor']):
        np.testing.assert_allclose(view,base,rtol=0.,atol=1.e-6)
    return view,True


def path(kind,site,i):
    check(kind in OPTIONS,'Invalid output')
    return LOCAL/kind/r.file(site,i).name


def inputs(kind):
    if kind=='restored':
        return d.prior.ready('phone')
    from . import predict
    return predict.ready()


def worker(item):
    kind,site,i,signals,frozen,previous=item
    with threadpool_limits(limits=1):
        a=r.load(site,i,signals)
        m=d.load(site,i,previous)
        if kind=='restored':
            level=d.prior.load('phone',site,i,frozen)['base'][:,2]
        else:
            from . import predict
            level=predict.load(site,i,frozen)[kind]
        y,rerun=compute(site,i,a,m,level,i==0)
        np.testing.assert_array_equal(y[:,2],level)
        f=path(kind,site,i)
        with f.open('xb') as out:
            np.savez_compressed(out,view=y)
        count=Counter(ticks=len(y),walks=1,replayed=int(rerun),control=int(i==0),
                      changed_level=int((level!=a['floor']).sum()),
                      changed_xy=int((np.linalg.norm(y[:,:2]-m[:,:2],axis=1)>.001).sum()))
        if i%5==0:
            print(kind,site,i+1,flush=True)
        return f.name,digest(f),count


def ready(kind):
    info=read(kind)
    f=LOCAL/kind/'index.json'
    check(info['source']==version(kind) and info['index']==digest(f),'Changed tracking stream')
    return json.loads(f.read_text('utf8'))


def load(kind,site,i,manifest):
    f=path(kind,site,i)
    check(manifest[f.name]==digest(f),'Changed replay')
    with np.load(f,allow_pickle=False) as state:
        return state['view']


def main(kind):
    src=version(kind)
    signals,previous,frozen=r.ready(),d.ready(),inputs(kind)
    jobs=[(kind,s,i,signals,frozen,previous) for s in SITES for i in range(rec.N[s])]
    check(len(jobs)==63 and not (HERE/(kind+'.json')).exists(),'Coverage or existing output')
    (LOCAL/kind).mkdir(exist_ok=False)
    total=Counter()
    index={}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for name,sha,stats in pool.map(worker,jobs):
            index[name]=sha
            total.update(stats)
    check(len(index)==total['walks']==63 and total['control']==5 and total['ticks']==56533
          and src==version(kind) and inputs(kind)==frozen and signals==r.ready() and previous==d.ready(),
          'Corrupt replay')
    f=LOCAL/kind/'index.json'
    with f.open('x',encoding='utf8') as out:
        json.dump(index,out,sort_keys=True)
    print(kind,total,flush=True)
    save(kind,dict(source=src,index=digest(f),counts=total))


if __name__=='__main__':
    main(sys.argv[1])
