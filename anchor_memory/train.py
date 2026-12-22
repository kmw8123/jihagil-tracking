"""Fit location quality and the expected change in 5m hits using only measured training endpoints."""
from collections import Counter
import json
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from . import base as b,features as f

MODEL=b.OUT/'memory.joblib'
LEADS=(0,1,3,6)


def version():
    return b.version('train','features')


def examples(s,v,r,y,z,t):
    state=f.prepare(s,v,r)
    at=t.searchsorted(y[1:,0],side='right')-1
    if np.any(at<0) or np.any(y[1:,0]-t[at]>.501):
        raise ValueError('Marker time')
    valid=np.isfinite(s).all(1)
    same=valid[at]&(s[at,2]==y[1:,3])
    u=v.cumsum()
    begin=b.before(np.where(valid,s[:,2],np.nan))
    target=z[1:]
    base=b.xy(s)
    baseline=abs(base[at]-target)<=5.
    stats=Counter(marks=len(at),floor=int(same.sum()),pass5=int((same&baseline).sum()))
    parts=[]
    for lag in LEADS:
        q=at//2-lag
        eligible=(2*q>=begin[at])&same
        if not eligible.any():
            continue
        j=q[eligible]
        stop=at[eligible]
        point=target[eligible]
        choice,ok,cols=f.candidates(state,r,j)
        # Transported target, training use only. The replay sees no endpoint times.
        gap=abs(choice+((u[stop]-u[2*j])-point)[:,None])
        hit=gap<=5.
        prior=baseline[eligible,None]
        gain=hit&~prior
        loss=~hit&prior
        d=abs(choice-base[2*j,None])
        usable=ok&(d>=.75)&(d<=35.)
        quality=.55*np.exp(-.5*(gap/3.)**2)+.45*hit
        weight=np.broadcast_to((1./usable.sum(1).clip(1))[:,None],ok.shape)
        if not lag:
            stats.update(reachable=int((gain&usable).any(1).sum()))
        if usable.any():
            parts.append((cols[usable],quality[usable].astype('f4'),
                gain[usable].astype('f4')-2.*loss[usable].astype('f4'),weight[usable].astype('f4')))
            stats.update(rows=int(usable.sum()),gains=int((gain&usable).sum()),losses=int((loss&usable).sum()))
    return parts,stats


def training():
    cache=b.c.ready()
    ctrl=b.p.c.load('control')['files']
    files=b.p.ready()
    parts=[]
    totals={}
    for yr in b.p.YEARS:
        for i in range(b.p.N[yr]):
            job=yr,'train',i
            w=b.p.load(job,files)
            s=b.p.c.inputs(job,ctrl)['on']
            v=w['v']
            for tag in ('route','session'):
                r=b.c.load(job,tag,cache)
                views={'proxy_'+tag:s}
                if tag=='session':
                    views['aligned']=f.surrogate(s,v,r)
                for k,screen in views.items():
                    rows,tally=examples(screen,v,r,w['mark'],w['z'],w['t'])
                    totals.setdefault(k,Counter()).update(tally)
                    for x,y,g,a in rows:
                        parts.append((x,y,g,a*(2. if k=='aligned' else 1.)))
        print(yr,totals,flush=True)
    values=[np.concatenate(col) for col in zip(*parts,strict=True)]
    return values,totals


def fit(x,y,w):
    return HistGradientBoostingRegressor(learning_rate=.085,max_leaf_nodes=18,min_samples_leaf=55,
        max_iter=85,early_stopping=False,l2_regularization=3.,random_state=714291).fit(x,y,sample_weight=w)


def main():
    b.OUT.mkdir(exist_ok=True,parents=True)
    src=version()
    (x,y,g,a),totals=training()
    a/=a.mean()
    print('features',x.shape,flush=True)
    data={'quality':fit(x,y,a),'gain':fit(x,g,a)}
    if src!=version() or sum(t['marks'] for t in totals.values())!=12096:
        raise ValueError('Changed trainer')
    joblib.dump(data,MODEL)
    obj=dict(source=src,rows=len(x),columns=x.shape[1],counts=totals,weights=b.p.hashfile(MODEL))
    (b.OUT/'fit.json').write_text(json.dumps(obj,indent=2),'utf8')
    print('trained',len(x))


def ready():
    meta=json.loads((b.OUT/'fit.json').read_text('utf8'))
    if meta['source']!=version() or meta['weights']!=b.p.hashfile(MODEL):
        raise ValueError('Stale memory model')
    return meta,joblib.load(MODEL)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
