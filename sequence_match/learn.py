"""Train on measured landmarks using only out-of-fold reference walks for alignment."""
from collections import Counter
import json
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from signal_sequence.early import before
from . import collect as c,features
from .collect import p

WEIGHTS=c.OUT/'path.joblib'
LEADS=(0,1,3,5)


def version():
    return dict(retrieval=c.version(),**{k:p.hashfile(c.HERE/(k+'.py')) for k in ('learn','features')})


def examples(w,s,r):
    v=w['v']
    x,ok=features.frame(s,v,r)
    y=w['mark'][1:]
    last=w['t'].searchsorted(y[:,0],side='right')-1
    target=w['z'][1:]
    if (last<0).any() or (y[:,0]-w['t'][last]>.501).any():
        raise ValueError('Bad marker clock')
    start=before(s[:,2])
    u=np.cumsum(v)
    base=features.xy(s)
    tally=Counter(marks=len(last))
    rows=[]
    for lag in LEADS:
        j=last//2-lag
        valid=(j>=0)&(j*2>=start[last])&(s[last,2]==y[:,3])
        k=j.clip(0)
        t=k*2
        usable=valid[:,None]&ok[k]
        # Only the targets use the displacement from the earlier instant to the marker.
        d=u[last]-u[t]
        err=abs(r['z'][k]+d[:,None]-target[:,None])
        prior=abs(base[t]+d-target)[:,None]
        near=err<=5.
        good=prior<=5.
        gain=near&~good
        loss=~near&good
        quality=.58*np.exp(-.5*(err/3.)**2)+.42*near
        if not lag:
            tally.update(same_level=int(valid.sum()),available=int(usable.any(1).sum()),
                pool=int((near&usable).any(1).sum()),first=int((near&usable)[:,0].sum()))
        tally.update(pairs=int(usable.sum()),fixed=int((gain&usable).sum()),lost=int((loss&usable).sum()))
        if usable.any():
            rows.append((x[k][usable],quality[usable],gain[usable].astype(float)-2.*loss[usable],
                         np.full(usable.sum(),1./(1.+.2*lag),dtype='f4')))
    return rows,tally


def train(a):
    controls=p.c.load('control')['files']
    files=p.ready()
    parts=[]
    stats={}
    for year in p.YEARS:
        stats[year]={name:Counter() for name in c.SPLITS}
        for i in range(p.N[year]):
            job=year,'train',i
            w=p.load(job,files)
            ctrl=p.c.inputs(job,controls)
            np.testing.assert_array_equal(w['v'],ctrl['v'])
            s=ctrl['on']
            np.testing.assert_allclose(w['f'],s[:,2],equal_nan=True)
            for name in c.SPLITS:
                parts0,count=examples(w,s,c.load(job,name,a))
                parts.extend(parts0)
                stats[year][name].update(count)
        print(year,stats[year],flush=True)
    x,y,gain,weight=[np.concatenate(col) for col in zip(*parts,strict=True)]
    def fit(target):
        return HistGradientBoostingRegressor(learning_rate=.085,max_iter=90,max_leaf_nodes=20,
            min_samples_leaf=65,early_stopping=False,random_state=714271,l2_regularization=4.
            ).fit(x,target,sample_weight=weight)
    models=dict(quality=fit(y),benefit=fit(gain))
    return models,dict(training=stats,pairs=len(x),features=x.shape[-1])


def main():
    src=version()
    models,log=train(c.ready())
    if src!=version():
        raise ValueError('Source changed')
    joblib.dump(models,WEIGHTS)
    log.update(source=src,weights=p.hashfile(WEIGHTS))
    (c.OUT/'fit.json').write_text(json.dumps(log,indent=2),'utf8')
    print('finished',log['pairs'],log['features'])


def ready():
    meta=json.loads((c.OUT/'fit.json').read_text('utf8'))
    if version()!=meta['source'] or p.hashfile(WEIGHTS)!=meta['weights']:
        raise ValueError('Stale training')
    return meta,joblib.load(WEIGHTS)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
