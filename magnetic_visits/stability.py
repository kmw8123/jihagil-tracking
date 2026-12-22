"""Ablate filtering of magnetic observations on the frozen channel comparisons."""
import numpy as np
from threadpoolctl import threadpool_limits
from . import smooth
from .replay import HERE,OUT,sha,train,rec,base,baseline,measure,tables,evaluate,version,MODES,json


def signature():
    return dict(prior=version(),frozen=sha(HERE/'metrics.json'),
                **{k:sha(HERE/k) for k in ('smooth.py','stability.py','SMOOTH.md')})


def compute():
    src=signature()
    cache=json.loads((OUT/'outputs.json').read_text('utf8'))
    prior=json.loads((HERE/'metrics.json').read_text('utf8'))
    if cache['source']!=version() or prior['source']!=version() or cache['weights']!=prior['weights']:
        raise ValueError('Stale estimates')
    saved=base.read_cache()
    rows,motion,switches=({m:{} for m in MODES} for _ in range(3))
    groups,ids=[],{}
    verify=0
    for year,n in rec.N.items():
        for i in range(n):
            f=rec.file(year,i)
            path=OUT/f'{year}-{i}.npz'
            if sha(path)!=cache['files'][path.name] or sha(f)!=saved['files'][f.name]:
                raise ValueError('Cache drift')
            with np.load(path,allow_pickle=False) as data:
                r=dict(data)
            with np.load(baseline.path((year,'validation',i)),allow_pickle=False) as data:
                v=data['v']
            frozen={}
            with np.load(f,allow_pickle=False) as data:
                t=data['t']
                for m in MODES:
                    s=data[m]
                    a=smooth.compare(s,v,r)
                    j=len(t)//2
                    part=smooth.compare(s[:j],v[:j],{k:x[:j] for k,x in r.items()})
                    for k,x in a.items():
                        np.testing.assert_allclose(x[:j],part[k],atol=1.e-7,rtol=0.)
                        if (not np.isfinite(x).all() or np.any(x[:,2]!=s[:,2])
                            or np.max(np.linalg.norm(np.diff(x[:,:2],axis=0),axis=1))>1.50001):
                            raise ValueError('Output bound')
                    measure(dict(screen=s,active=v),a,motion[m],switches[m])
                    frozen[m]=a
                    verify+=1
            with np.load(rec.source(year,i),allow_pickle=False) as data:
                y=data['POSI']
            points=base.points(y)
            code=year,min(points,points[::-1])
            groups.extend([ids.setdefault(code,len(ids))]*(len(y)-1))
            for m,a in frozen.items():
                for k,x in a.items():
                    rows[m].setdefault(k,[]).append(evaluate(t,x,y,rec.geo(year)[0]['origin']))
    modes={}
    for m in MODES:
        data={k:np.vstack(v) for k,v in rows[m].items()}
        stats={k:tables(v) for k,v in data.items()}
        diff={t:{k:base.paired(data[t],a,np.array(groups)) for k,a in data.items()} for t in ('baseline','short')}
        for k,s in stats.items():
            v=motion[m][k]
            v['ratio']=round(v.pop('distance')/v.pop('imu'),6)
            if k in diff and s!=prior['modes'][m]['groups']['all'][k]:
                raise ValueError('Prior mismatch')
            print(m,k,s['pass3'],s['pass5'],s['changes_joint'],v['reverse'],v['reverse_2s'])
        modes[m]=dict(scores=stats,motion=motion[m],paired=diff)
    if verify!=126 or len(ids)!=25 or signature()!=src:
        raise ValueError('Checks')
    train.dump(HERE/'stability.json',dict(source=src,checks=verify,modes=modes))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        compute()
