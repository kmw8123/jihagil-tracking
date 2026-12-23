"""Generate private development streams before grading. Keep all location signals local."""
import sys,json
import numpy as np
from threadpoolctl import threadpool_limits
from route_transfer import combined as c
from motion_radius import evaluate as previous,learn
from . import LOCAL,MODES,SITES,source,save,read,digest,check,peaks


def signature(mode):
    return source('__init__.py peaks.py cache.py ../motion_radius/results-'+mode+'.json') | {
        '../motion_radius/'+k:v for k,v in previous.provenance(mode).items()}


def path(site,i,mode):
    check(site in SITES and i in range(c.infer.rec.N[site]) and mode in MODES,'Only development walks')
    return LOCAL/f'{site}-{mode}-{i}.npz'


def ready(mode):
    name='cache-'+mode
    info=read(name)
    manifest=json.loads((LOCAL/(name+'.json')).read_text('utf8'))
    check(info['source']==signature(mode) and len(manifest['files'])==info['checks']==63 and
          digest(LOCAL/(name+'.json'))==info['manifest'],'Changed candidate inputs')
    return manifest['files']


def load(site,i,mode,files):
    file=path(site,i,mode)
    check(digest(file)==files[file.name],'Changed candidates')
    with np.load(file,allow_pickle=False) as f:
        return dict(f)


def generate(site,i,mode,files,prepared,atlas,keys,bank):
    a=c.infer.get(site,i,mode,files)
    job=site,'validation',i
    w=c.p.load(job,prepared)
    check(not {'z','mark','POSI'}&set(w),'Reference data present')
    np.testing.assert_array_equal(a['t'],w['t'])
    enabled=False
    if mode=='phone':
        w={k:w[k] for k in ('t','mag','valid')}
    else:
        with np.load(c.p.pm.cache(job,'full'),allow_pickle=False) as f:
            enabled=not bool(f['pressure']) and len(np.unique(bank['floor']))>1
    base=c.project(w,a,mode,keys,bank,enabled)
    levels=base[:,2]
    v=a['v']
    check(np.isfinite(base).all(),'Missing prior')
    z,q=atlas.infer(w,v,levels,keys,mode)
    n=len(v)//2
    prefix=({k:v[:n] for k,v in w.items()} if mode=='phone' else c.infer.truncate(w,n))
    zp,qp=atlas.infer(prefix,v[:n],levels[:n],keys,mode)
    np.testing.assert_allclose(zp,z[:n],rtol=0.,atol=1.e-4)
    np.testing.assert_allclose(qp,q[:n],rtol=0.,atol=1.e-5)
    return dict(t=w['t'],origin=a['origin'],base=base,v=v,z=z,q=q)


def main(mode):
    src=signature(mode)
    files=c.infer.frozen()
    prepared=c.p.ready()
    check(previous.provenance(mode)==read('../motion_radius/results-'+mode)['source'],'Model changed')
    LOCAL.mkdir(exist_ok=True,parents=True)
    hashes={}
    ticks=0
    for site in SITES:
        atlas=peaks.Atlas(learn.load(site,mode))
        if mode=='research':
            rows=c.p.train(site,prepared)
            keys=c.levels.h.channels(rows)
            bank=c.levels.h.join([c.levels.h.marker(w,keys) for w in rows])
        else:
            keys=bank=None
        for i in range(c.infer.rec.N[site]):
            a=generate(site,i,mode,files,prepared,atlas,keys,bank)
            f=path(site,i,mode)
            np.savez_compressed(f,**a)
            hashes[f.name]=digest(f)
            ticks+=len(a['t'])
        print(mode,site,len(hashes),ticks,flush=True)
    check(src==signature(mode) and prepared==c.p.ready() and files==c.infer.frozen() and
          ticks==56533 and len(hashes)==63,'Coverage or cache changed')
    name='cache-'+mode
    file=LOCAL/(name+'.json')
    with file.open('x',encoding='utf8',newline='\n') as out:
        json.dump(dict(files=hashes),out)
    save(name,dict(source=src,checks=len(hashes),ticks=ticks,manifest=digest(file)))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
