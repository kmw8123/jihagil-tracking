"""Create causal magnetic proposals without loading evaluation positions."""
from collections import Counter
import sys,json
import numpy as np
from threadpoolctl import threadpool_limits
from reception_path import replay as schedules
from segment_motion import evaluation as streams
from magnetic_path import model as m,fit,field
from future_risk import trees
from . import receiver,training,LOCAL,HERE,KINDS,SITES,read,save,stamp,check,digest

MODES=('none','sparse','full','research','common')


def version():
    base=stamp('PLAN.md __init__.py receiver.py prepare.py training.py ../magnetic_path/fit-phone.json '
         '../magnetic_path/fit-research.json ../magnetic_path/weights-phone.json '
         '../magnetic_path/weights-research.json ../reception_path/replay.py ../reception_path/screens.json '
         '../segment_motion/evaluation.py ../segment_motion/prepare.py ../segment_motion/streams.json '
         '../segment_motion/cache.py ../segment_motion/input-phone.json')
    return base|{'../magnetic_path/'+k:v for k,v in fit.version().items()}


def inputs(mode):
    src=schedules.ready()
    if mode in ('common','research'):
        for site,i,a,view,base,origin in streams.inputs('phone' if mode=='common' else 'research'):
            d=schedules.load(site,i,src)
            np.testing.assert_array_equal(d['t'],a['t'])
            np.testing.assert_allclose(d['origin'],origin,rtol=0,atol=1.e-8)
            pulse=d['none_pulse' if mode=='common' else 'full_pulse']
            yield site,i,a,view,base,origin,pulse
    else:
        check(mode in schedules.MODES,'Invalid schedule')
        name=mode+'_'+mode
        for site in SITES:
            for i in range(schedules.infer.rec.N[site]):
                d=schedules.load(site,i,src)
                a=dict(t=d['t'],s=d[mode],v=d[mode+'_v'],z=d[name+'_z'],score=d[name+'_q'])
                yield site,i,a,d[name],d[name],d['origin'],d[mode+'_pulse']
    check(src==schedules.ready(),'Changed upstream estimate')


def predict(a,view,base,mag,ok,pulse,atlas,banks,n):
    q={k:a[k][:(n+1)//2] if k in ('z','score') else a[k][:n] for k in ('t','s','v','z','score')}
    data=m.inputs(atlas,q,view[:n],base[:n],mag[:n],ok[:n])
    trust=receiver.signals(q['t'],pulse[:n])['trust'][data['row']]
    def rank(x):
        out=np.zeros(len(x))
        for name,w in [('phone',1.-trust),('research',trust)]:
            use=w>0
            if use.any():
                out[use]+=w[use]*trees.predict(banks[name],x[use])
        return out
    return m.choose(data,rank)


def prepare(mode):
    check(mode in MODES,'Development only')
    src=version()
    banks={}
    for k in KINDS:
        doc=read('../magnetic_path/weights-'+k)
        check(doc['mode']==k and doc['threshold']==.02 and doc['source']==fit.version(),'Stale bank')
        banks[k]=doc['model']
    files=schedules.p.ready()
    dest=LOCAL/('dev-'+mode)
    dest.mkdir(parents=True,exist_ok=True)
    check(not dest.is_symlink() and not dest.resolve().is_relative_to(HERE.parent),'Cache outside repository')
    counts=Counter()
    index={}
    sizes={}
    for site,i,a,view,base,origin,pulse in inputs(mode):
        if site not in sizes:
            rows=schedules.p.train(site,files)
            atlas=field.Atlas([field.routes(w) for w in rows])
            sizes[site]=dict(train=len(rows),points=len(atlas.data['z']))
            print(mode,site,counts['walks'],flush=True)
        check(site==next(reversed(sizes)),'Unexpected walk order')
        w=schedules.p.load((site,'validation',i),files)
        check(not {'mark','POSI','z'}&set(w),'Reference position in input')
        np.testing.assert_array_equal(w['t'],a['t'])
        check(np.isfinite(base).all() and np.isfinite(a['v']).all(),'Missing inputs')
        args=(a,view,base,w['mag'],w['valid'],pulse,atlas,banks)
        n=len(base)
        result=predict(*args,n)
        early=predict(*args,n//2)
        for x,y in zip(result,early,strict=True):
            np.testing.assert_array_equal(x[:len(y)],y)
        target,score,_=result
        fn,sha=training.write(dest,site,i,t=a['t'],v=a['v'],base=base,pulse=pulse,
                           origin=origin,target=target,score=score)
        index[fn]=sha
        counts.update(walks=1,cuts=1,ticks=n,received=int(pulse.any(1).sum()),
                      available=int(np.isfinite(score).sum()),proposed=int((score>.02).sum()))
    check(len(index)==63 and counts['ticks']==56533 and files==schedules.p.ready() and src==version(),
          'Incomplete replay')
    path=dest/'manifest.json'
    if path.exists():
        check(json.loads(path.read_text('utf8'))==index,'Stale manifest')
    else:
        with path.open('x',encoding='utf8',newline='\n') as out:
            json.dump(index,out)
    print(mode,counts,flush=True)
    save('inputs-'+mode,dict(source=src,index=digest(path),mode=mode,counts=counts,sites=sizes))


def walks(mode):
    check(mode in MODES,'Development only')
    root=LOCAL/('dev-'+mode)
    doc=read('inputs-'+mode)
    check(doc['source']==version() and digest(root/'manifest.json')==doc['index'],'Changed cache')
    index=json.loads((root/'manifest.json').read_text('utf8'))
    for site in SITES:
        for i in range(schedules.infer.rec.N[site]):
            fn=root/(site+'-'+str(i)+'.npz')
            check(index[fn.name]==digest(fn),'Changed signals')
            with np.load(fn,allow_pickle=False) as d:
                yield site,i,dict(d)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        prepare(sys.argv[1])
