"""Learn site-independent evidence scores from reference-disjoint real walks."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from signal_sequence import prepare as p,train as split
from radio_shadow.streams import digest,dump,jsonfile
from . import field

HERE=Path(__file__).resolve().parent
OUT=Path(os.getenv('LOCALAPPDATA',Path.home()/'.cache'))/'Jihagil'/'route-transfer01'
FILE=OUT/'scores.joblib'
MODES=('joint','motion')


def code(*names):
    return {k:digest(HERE/k) for k in names}


def version():
    return code('PLAN.md','MODEL.md','field.py','train.py','../signal_sequence/prepare.py',
                '../signal_sequence/history.py','../sequence_match/samples.py',
                '../corridor_bank/crossfit.py','../aihub71420/advantage_data.py')


def examples(w,keys,atlas,mode):
    y=w['mark'][1:]
    k=w['t'].searchsorted(y[:,0],side='right')-1
    if (k<0).any() or (y[:,0]-w['t'][k]>.501).any():
        raise ValueError('Bad training clock')
    v=w['v']
    f=w['f']
    q=field.profile(w,v,f,keys,mode=='joint')
    start=field.before(f)
    same=f[k]==y[:,3]
    a=k[:,None]//2-np.array([0,2,4])
    i,j=np.nonzero(same[:,None]&(a*2>=start[k,None]))
    t=a[i,j]
    u=v.cumsum()
    reference=w['z'][1:][i]-u[k[i]]+u[t*2]
    stats=Counter(walks=1,marks=len(y),levels=int(same.sum()))
    parts=[]
    for ticks,z,ok,x in field.batches(q,atlas,np.unique(t)):
        # Several labels can supervise the same tick. Only their costs use the
        # motion and the true position that become available after the query.
        l,r=np.nonzero(ticks[:,None]==t)
        dist=abs(z[l]-reference[r,None])
        score=.55*np.exp(-.5*(dist/3.)**2)+.45*(dist<=5.)
        valid=ok[l]
        if not valid.any():
            continue
        weight=np.broadcast_to(1./(1.+.25*j[r,None]),valid.shape)
        parts.append((x[l][valid],score[valid],weight[valid]))
        stats.update(pairs=int(valid.sum()),near=int(((dist<=5.)&valid).sum()),
                     available=int((((dist<=5.)&valid).any(1)&(j[r]==0)).sum()))
    return parts,stats


def worker(year):
    with threadpool_limits(limits=1):
        counts={}
        pairs={k:[] for k in MODES}
        walks=p.train(year,p.ready())
        y=[w['mark'] for w in walks]
        for name,fn in [('route',split.split_indices),('session',split.sessions)]:
            seen=set()
            for _,ref,query in fn(y):
                if set(ref)&set(query) or set(query)&seen or len(ref)+len(query)!=len(y):
                    raise ValueError('Fold leak')
                seen.update(query)
                keys,atlas=field.build([walks[k] for k in ref])
                for i in query:
                    for mode in MODES:
                        parts,tally=examples(walks[i],keys,atlas,mode)
                        counts.setdefault(name+'_'+mode,Counter()).update(tally)
                        pairs[mode].extend(parts)
            if seen!=set(range(len(y))):
                raise ValueError('Missing training walk')
        print(year,'fit inputs ready',len(walks),flush=True)
        return {k:tuple(np.concatenate(a) for a in zip(*v,strict=True)) for k,v in pairs.items()},counts


def main():
    src=version()
    data=[]
    counts={}
    OUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        for year,(rows,tally) in zip(p.YEARS,pool.map(worker,p.YEARS),strict=True):
            counts[year]=tally
            data.append(rows)
    models={}
    sizes={}
    for mode in MODES:
        x,y,w=[np.concatenate(a) for a in zip(*(v[mode] for v in data),strict=True)]
        sizes[mode]=dict(pairs=len(y),features=x.shape[1])
        models[mode]=HistGradientBoostingRegressor(random_state=714338,max_iter=100,
            learning_rate=.08,max_leaf_nodes=18,l2_regularization=4.,min_samples_leaf=55,
            early_stopping=False).fit(x,y,sample_weight=w/w.mean())
    if src!=version() or sum(k['route_joint']['marks'] for k in counts.values())!=4032:
        raise ValueError('Training inputs changed')
    joblib.dump(models,FILE)
    dump(HERE/'training.json',dict(source=src,counts=counts,sizes=sizes,weights=digest(FILE)))
    print('Trained',sizes,flush=True)


def ready():
    report=jsonfile(HERE/'training.json')
    if report['source']!=version() or report['weights']!=digest(FILE):
        raise ValueError('Learned model changed')
    return report,joblib.load(FILE)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
