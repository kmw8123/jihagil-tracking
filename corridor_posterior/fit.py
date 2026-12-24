"""Fit a location likelihood without building, absolute coordinates or display identity."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn import __version__
from survey_mix import survey
from survey_mix.fit import serialize
from future_risk import trees
from . import field,SITES,check,save,stamp

STREAMS=('session','route','phone')


def version():
    return stamp('MODEL.md __init__.py field.py fit.py ../survey_mix/survey.py ../survey_mix/survey.json '
          '../survey_mix/fit.py ../history_rank/survey.py ../history_rank/survey.json '
          '../signal_sequence/prepare.py ../future_risk/trees.py')


def convert(w,history,mode):
    for k in ('v','t'):
        np.testing.assert_array_equal(w[k],history[k])
    s,b,z,q=[history[mode+'_'+key] for key in ('s','view','z','q')]
    return dict(v=history['v'],base=b,reference=s[:,2],z=z,score=q)


def examples(w,d):
    y=w['mark'][1:]
    k=w['t'].searchsorted(y[:,0],side='right')-1
    check((k>=0).all() and (y[:,0]-w['t'][k]<=.501).all(),'Label timing')
    eligible=field.parts(d)[0][k]&(d['base'][k,2]==y[:,3])
    stats=Counter(walks=1,marks=len(k),eligible=int(eligible.sum()))
    if not eligible.any():
        return None,stats
    x,z,ok=field.features(d,k[eligible])
    distance=abs(z-w['z'][1:][eligible,None])
    check(ok[:,0].all() and np.isfinite(distance).all(),'Marker gap')
    stats.update(pairs=int(ok.sum()),current=int((distance[:,0]<=5.).sum()),
               reachable=int(((distance<=5.)&ok).any(1).sum()))
    return (x,ok,distance),stats


def training():
    seq=survey.sv.rt.p
    sig=seq.ready()
    sess=survey.ready()
    route=survey.sv.ready()['files']
    stats={}
    blocks={}
    for s in SITES:
        part={k:[] for k in STREAMS}
        counts={k:Counter() for k in part}
        for i,w in enumerate(seq.train(s,sig)):
            orig=survey.sv.load(s,i,route)
            alt=survey.load(s,i,sess)
            for k,h,m in (('session',alt,'research'),('route',orig,'research'),('phone',orig,'phone')):
                data,stat=examples(w,convert(w,h,m))
                if data is not None:
                    part[k].append(data)
                counts[k].update(stat)
        blocks[s]={k:tuple(np.concatenate(a) for a in zip(*part[k],strict=True)) for k in part}
        stats[s]=counts
        print(s,dict(counts['session']),flush=True)
    check(sess==survey.ready() and sig==seq.ready() and route==survey.sv.ready()['files'],'Train changed')
    return blocks,stats


def utility(d):
    return .6*(d<=5.)+.25*(d<=3.)+.15*np.exp(-.5*(d/4.)**2)


def fit(blocks,hold=None):
    rows=[]
    for s,streams in blocks.items():
        if s==hold:
            continue
        for k,(x,ok,dist) in streams.items():
            weights=np.broadcast_to(1./ok.sum(1,keepdims=True),ok.shape)
            rows.append((x[ok],utility(dist[ok]),weights[ok]))
    x,y,w=[np.concatenate(q) for q in zip(*rows,strict=True)]
    return HistGradientBoostingRegressor(max_iter=88,max_leaf_nodes=12,learning_rate=.075,
             min_samples_leaf=90,l2_regularization=7.,random_state=714371,early_stopping=False
           ).fit(x,y,sample_weight=w/w.mean())


def main():
    src=version()
    blocks,stats=training()
    for s,part in blocks.items():
        model=fit(blocks,s)
        for k,(x,ok,d) in part.items():
            value=np.full(ok.shape,-1.e4)
            value[ok]=model.predict(x[ok])
            row=np.arange(len(x))
            stats[s][k].update(chosen=int((d[row,value.argmax(1)]<=5.).sum()))
        print('held',s,[(k,a['current'],a['chosen']) for k,a in stats[s].items()],flush=True)
    model=fit(blocks)
    doc=serialize(model,'gain')
    diff=0.
    for part in blocks.values():
        for x,ok,_ in part.values():
            x=x[ok]
            diff=max(diff,float(abs(trees.predict(doc,x)-model.predict(x)).max()))
    check(diff<1.e-10 and src==version(),'Serialization')
    totals={k:sum((v[k] for v in stats.values()),Counter()) for k in STREAMS}
    save('weights',dict(source=src,sites=stats,total=totals,max_diff=diff,model=doc,sklearn=__version__))
    print(totals,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
