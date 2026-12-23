"""Keep each route and its reverse together while varying the training fraction."""
import sys,json
from collections import Counter
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from . import LOCAL,folds,learn,stamp,read,digest,check,SITES,save
g=folds.g
ref=folds.folds


def version(mode):
    return folds.version(mode)|stamp('coverage.py COVERAGE.md cross-'+mode+'.json '
                                    '../signal_match/score.py ../signal_match/gate.py')


def nearest(net,query):
    pts=net['points']
    lookup=cKDTree(np.c_[pts[:,0]*1000.,pts[:,1:]])
    tally=Counter()
    for w in query:
        z=w['z'][1:]
        obs=np.c_[w['mark'][1:,3]*1000.,z.real,z.imag]
        dist=lookup.query(obs)[0]
        tally.update(n=len(obs),within3=int((dist<=3.).sum()),within5=int((dist<=5.).sum()))
    return tally


def split(rows):
    routes=[ref.undirected(ref.seq(w['mark'])) for w in rows]
    ids=ref.folds([w['mark'] for w in rows])
    check(set(ids)==set(range(4)),'Need four route groups')
    for j in range(4):
        subset=np.flatnonzero(ids==j)
        bank=np.flatnonzero(ids!=j)
        check(not {routes[i] for i in bank}&{routes[i] for i in subset},'Route overlap')
        yield j,bank,subset


def root(mode):
    check(mode in ('research','phone'),'Invalid view')
    return LOCAL/('four-'+mode)


def fit(section,home,label,mode):
    keys=g.learn.h.channels(section) if mode=='research' else None
    x,y,grid,targets,_=g.learn.assemble(section,keys,mode)
    net=grid|g.learn.fit(x,targets,y)
    graph,_=learn.fit(section)
    path=home/(label+'.npz')
    with path.open('xb') as f:
        np.savez_compressed(f,**net)
    return net,graph,keys,digest(path)


def main(mode):
    src=version(mode)
    files=folds.ready(mode)
    prepared=g.p.ready()
    home=root(mode)
    home.mkdir(exist_ok=False)
    hashes={}
    stats={}
    for s in SITES:
        rows=g.p.train(s,prepared)
        initial=Counter()
        for _,bank,sub in ref.split(rows):
            old,_=learn.fit([rows[i] for i in bank])
            initial.update(nearest(old,[rows[i] for i in sub]))
        stats[s]=dict(initial=initial,folds=[])
        for j,bank,sub in split(rows):
            net,nodes,keys,sha=fit([rows[i] for i in bank],home,f'net-{s}-{j}',mode)
            hits=nearest(nodes,[rows[i] for i in sub])
            model=folds.f.Map(nodes,net)
            steps=0
            for i in sub:
                w=rows[i]
                old=folds.load(mode,s,int(i),files)
                a={k:old[k] for k in ('base','t','v')}
                p,fresh=g.observations(g.inputs(w,mode),a,net,mode,keys)
                out,x=folds.f.replay(model,p,a['base'],a['v'],fresh)
                result=a|dict(raw_graph=out['raw_graph'],raw_near=out['raw_near'],
                              x_graph=x['graph'],x_near=x['near'],fresh=fresh)
                dst=home/f'{s}-{i}.npz'
                with dst.open('xb') as f:
                    np.savez_compressed(f,**result)
                hashes[dst.name]=digest(dst)
                steps+=len(p)
            stats[s]['folds'].append(dict(bank=len(bank),excluded=len(sub),weights=sha,ticks=steps,**hits))
        print(mode,s,initial,sum(r['within5'] for r in stats[s]['folds']),flush=True)
    steps=sum(r['ticks'] for doc in stats.values() for r in doc['folds'])
    check(steps==139021 and len(hashes)==311 and src==version(mode)
          and files==folds.ready(mode) and prepared==g.p.ready(),'Incomplete regeneration')
    dst=home/'manifest.json'
    with dst.open('x',encoding='utf8') as f:
        json.dump(hashes,f,sort_keys=True)
    save('four-'+mode,dict(mode=mode,source=src,sites=stats,index=digest(dst)))


def ready(mode):
    report=read('four-'+mode)
    home=root(mode)
    manifest=home/'manifest.json'
    check(digest(manifest)==report['index'] and report['source']==version(mode),'Stale survey')
    for site,s in report['sites'].items():
        for j,row in enumerate(s['folds']):
            check(digest(home/f'net-{site}-{j}.npz')==row['weights'],'Network mismatch')
    return json.loads(manifest.read_text('utf8'))


def load(mode,s,i,files):
    check(s in SITES and i in range(g.p.N[s]),'Training only')
    file=root(mode)/f'{s}-{i}.npz'
    check(digest(file)==files[file.name],'Altered survey')
    with np.load(file,allow_pickle=False) as d:
        return dict(d)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
