"""Local signal networks for three further development sites. Never read the contest test."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
from route_transfer import site17 as site,combined as c
from radius_trail import peaks
from . import generate as g,evaluate as e,source,save,read,digest,LOCAL,check


def version():
    return e.version('research')|source('external.py recover.py RECOVERY.md ../route_transfer/combined.json '
             '../route_transfer/site17.py ../radius_trail/peaks.py ../route_transfer/handoff.py '
             '../route_transfer/levels.py ../route_transfer/combined.py ../route_transfer/infer.py')


def fit(name,rows,root):
    keys=g.learn.h.channels(rows)
    x,labels,grid,y,used=g.learn.assemble(rows,keys,'research')
    net=grid|g.learn.fit(x,y,labels)
    f=root/(name+'-net.npz')
    with f.open('xb') as out:
        np.savez_compressed(out,**net)
    info=dict(n=len(rows),used=used,frames=len(x),centres=y.shape[1],weights=digest(f))
    return net,info


def generate(name,rows,manifest,files,net):
    grid,keys=g.survey(rows,net,'research')
    atlas=peaks.Atlas(net)
    bank=c.levels.h.join([c.levels.h.marker(w,keys) for w in rows])
    multi=len(np.unique(bank['floor']))>1
    for i,(_,w) in enumerate(site.validation(name,manifest)):
        check(not {'mark','z','POSI'}&set(w),'Unexpected labels')
        old=c.infer.get(name,i,'external',files)
        enabled=multi and not bool(w['gyro'])
        screen=c.project(w,old,'external',keys,bank,enabled)
        a=dict(base=screen,v=old['v'],t=old['t'])
        np.testing.assert_array_equal(w['v'],a['v'])
        raw=g.encode(w,a,net,grid,'research',keys,True)
        q,fresh=g.observations(g.inputs(w,'research'),a,net,'research',keys)
        z,s=atlas.decode(q,screen[:,2])
        yield i,raw|dict(peak=z[:,0],power=s[:,0],gyro=w['gyro'],origin=old['origin'])


def main():
    src=version()
    manifest=site.ready()
    files=c.infer.frozen()
    check(c.version()==read('../route_transfer/combined')['source'],'Changed prior')
    root=LOCAL/'extra-float'
    root.mkdir(exist_ok=False)
    runs={}
    hashes={}
    for name in site.SITES:
        rows=site.training(name,manifest)
        net,runs[name]=fit(name,rows,root)
        seen=ticks=0
        for i,a in generate(name,rows,manifest,files,net):
            path=root/f'{name}-{i}.npz'
            with path.open('xb') as out:
                np.savez_compressed(out,**a)
            hashes[path.name]=digest(path)
            ticks+=len(a['t'])
            seen+=1
        runs[name].update(walks=seen,ticks=ticks)
        print(name,seen,ticks,flush=True)
    check(len(hashes)==9 and sum(x['ticks'] for x in runs.values())==14739
          and sum(x['n'] for x in runs.values())==25 and manifest==site.ready()
          and src==version() and files==c.infer.frozen(),'Extra site coverage')
    index=root/'index.json'
    with index.open('x',encoding='utf8') as out:
        json.dump(hashes,out)
    save('external',dict(source=src,sites=runs,index=digest(index)))


def load(name,i):
    check(name in site.SITES and i in range(len(site.codes(name,'validation'))),'Development only')
    root=LOCAL/'extra-float'
    lock=read('external')
    index=root/'index.json'
    path=root/f'{name}-{i}.npz'
    check(lock['source']==version() and digest(index)==lock['index'] and
          digest(path)==json.loads(index.read_text('utf8'))[path.name],'Cache changed')
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
