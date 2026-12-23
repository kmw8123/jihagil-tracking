"""Recompute both particle filters after removing pressure from the raw packet set."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from threadpoolctl import threadpool_limits
from recorder_channels import replay as rec,evaluate as ref
from . import HERE,LOCAL,SITES,check,digest,read,stamp,save


def version():
    names='__init__.py PLAN.md replay.py ../recorder_channels/evaluate.py ../floors/model.py '
    names+='../recovery/beam.py ../compass/train.py ../recorder_channels/metrics.json'
    return stamp(names)|{'../'+k:v for k,v in rec.signature().items()}


def without_pressure(data):
    if set(data)!=set(rec.CHANNELS) or data['PRES'].ndim!=2 or data['PRES'].shape[1]!=2:
        raise ValueError('Invalid phone channels')
    return data|dict(PRES=data['PRES'][:0].copy())


def file(site,i):
    rec.source(site,i)
    return LOCAL/f'{site}-{i}.npz'


def motion(site,start,masked,enabled):
    raw,ahrs=rec.sensors(masked,enabled,True)
    o,d,p,_=rec.trace(site,start,raw,ahrs)
    check(not len(raw['PRES']) and np.isnan(o['p']).all() and not o['X'][:,86:].any(),
          'Pressure features must be missing or zero')
    direct=rec.variants(o,d,ahrs)[0]['direct']
    v=.5*direct['old']*direct['gyro']*np.exp(1j*np.angle(direct['az']))
    return dict(t=o['t'],floor=d['floor'],v=v,screen=p)


def run(item):
    site,i,expected=item
    with threadpool_limits(limits=1):
        f=rec.file(site,i)
        check(rec.sha(f)==expected,'Recorder source mismatch')
        start,original=rec.record(site,i)
        masked=without_pressure(original)
        with np.load(f,allow_pickle=False) as a:
            t=a['t']
            present=bool(a['pressure'])
            check(present==bool(len(original['PRES'])),'Inconsistent initial status')
            fields={}
            for key in ('both','rotation'):
                h=motion(site,start,masked,key=='both')
                np.testing.assert_array_equal(h['t'],t)
                if not present:
                    np.testing.assert_allclose(h['screen'],a[key],rtol=0.,atol=1.e-6)
                if fields:
                    for col in ('v','floor'):
                        np.testing.assert_array_equal(fields[col],h[col])
                fields.update({key:h['screen']},v=h['v'],floor=h['floor'])
            if i==0:
                n=min(120,len(t)//2)
                cut={k:s[s[:,0]<=t[n-1]+.24] for k,s in masked.items()}
                short=motion(site,start,cut,True)
                for name in ('screen','floor','v'):
                    np.testing.assert_allclose(short[name],fields['both' if name=='screen' else name][:n],
                                               atol=1.e-6,rtol=0.)
            stats=Counter(walks=1,ticks=len(t),pressure=int(present),checked=int(i==0),
                          changed_floor=int((fields['floor']!=a['both'][:,2]).sum()))
        target=file(site,i)
        with target.open('xb') as out:
            np.savez_compressed(out,t=t,present=present,**fields)
        print(site,i+1,len(t),flush=True)
        return stats,target.name,digest(target)


def ready():
    doc=read('masked')
    f=LOCAL/'index.json'
    check(doc['source']==version() and doc['index']==digest(f),'Changed raw stage')
    return json.loads(f.read_text('utf8'))


def load(site,i,manifest):
    path=file(site,i)
    check(manifest[path.name]==digest(path),'Changed masked input')
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def main():
    src=version()
    inputs=ref.read_cache()
    check(not LOCAL.resolve().is_relative_to(HERE.parent),'Private output folder required')
    jobs=[(s,i,inputs['files'][rec.file(s,i).name]) for s in SITES for i in range(rec.N[s])]
    check(len(jobs)==63 and not (HERE/'masked.json').exists(),'Unknown selection or existing result')
    LOCAL.mkdir(parents=True,exist_ok=False)
    index={}
    stats={}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for (site,i,_),(d,name,sha) in zip(jobs,pool.map(run,jobs),strict=True):
            stats.setdefault(site,Counter()).update(d)
            index[name]=sha
    total=sum(stats.values(),Counter())
    check(src==version() and inputs==ref.read_cache() and len(index)==63 and
          (total['walks'],total['ticks'],total['pressure'],total['checked'])==(63,56533,51,5),'Bad total')
    f=LOCAL/'index.json'
    with f.open('x',encoding='utf8') as out:
        json.dump(index,out,sort_keys=True)
    save('masked',dict(source=src,index=digest(f),total=total,sites=stats))


if __name__=='__main__':
    main()
