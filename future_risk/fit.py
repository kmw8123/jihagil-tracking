"""Fit four risk classifiers and four paired benefit regressors on training walks."""
from collections import Counter
import json
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score
from sklearn import __version__
from threadpoolctl import threadpool_limits
from survey_mix import survey as sv
from survey_mix.fit import serialize
from . import features as ft,read,save,stamp,SITES,HERE,LOCAL,check,digest

SV=sv.sv


def version():
    return stamp('PLAN.md __init__.py features.py fit.py ../survey_mix/survey.py '
          '../survey_mix/survey.json ../survey_mix/fit.py ../history_rank/survey.json '
          '../history_rank/survey.py ../history_rank/estimator.py ../route_transfer/online.py')


def samples(mode):
    index=sv.ready() if mode=='research' else SV.ready()
    files=sv.rt.p.ready()
    blocks={sec:[] for sec in ft.SECONDS}
    counts={sec:{} for sec in ft.SECONDS}
    n=0
    for site in SITES:
        for sec in ft.SECONDS:
            counts[sec][site]=Counter()
        for i,w in enumerate(sv.rt.p.train(site,files)):
            h=sv.load(site,i,index) if mode=='research' else SV.load(site,i,index['files'])
            for key in ('v','t'):
                np.testing.assert_array_equal(h[key],w[key])
            a=dict(s=h[mode+'_s'],v=h['v'],t=h['t'],z=h[mode+'_z'],score=h[mode+'_q'])
            for sec in ft.SECONDS:
                block,stats=ft.examples(a,h[mode+'_view'],w['mark'][1:],w['z'][1:],mode=='research',sec)
                blocks[sec].append((site,block))
                counts[sec][site].update(stats)
            n+=1
        print(mode,site,n,flush=True)
    check(n==311 and index==(sv.ready() if mode=='research' else SV.ready())
          and files==sv.rt.p.ready(),'Training inputs changed')
    return blocks,counts


def fit(rows,counts):
    x,y,c,g,w=[np.concatenate(col) for col in zip(*(r[1] for r in rows),strict=True)]
    sites=np.concatenate([np.full(len(r[1][1]),r[0]) for r in rows])
    total=sum(counts.values(),Counter())
    check(total['marks']==4032 and total['rows']==len(x) and total['pairs']==len(c)
          and np.isclose(w.sum(),len(y)),'Counts changed')
    args=dict(random_state=714911,max_iter=72,learning_rate=.065,max_leaf_nodes=9,
              min_samples_leaf=36,l2_regularization=5.,early_stopping=False)
    oof=np.full(len(x),np.nan)
    for site in SITES:
        test=sites==site
        model=HistGradientBoostingClassifier(**args).fit(x[~test],y[~test])
        oof[test]=model.predict_proba(x[test])[:,1]
    check(np.isfinite(oof).all(),'Missing training forecasts')
    cutoff=float(np.quantile(oof,.90))
    stats=dict(positive=int(y.sum()),ap=round(float(average_precision_score(y,oof)),6),
               alarm=int((oof>=cutoff).sum()),hit=int(y[oof>=cutoff].sum()),cutoff=cutoff)
    risk=HistGradientBoostingClassifier(**args).fit(x,y)
    gain=HistGradientBoostingRegressor(**(args|dict(min_samples_leaf=88))).fit(c,g,sample_weight=w/w.mean())
    doc=dict(risk=serialize(risk,'risk'),gain=serialize(gain,'gain'),cutoff=cutoff)
    print(total,stats,flush=True)
    return doc,dict(total=total,sites=counts,oof=stats)


def main(mode):
    check(mode in ('research','phone'),'Unknown input')
    src=version()
    blocks,counts=samples(mode)
    models={}
    summary={}
    for sec in ft.SECONDS:
        models[sec],summary[sec]=fit(blocks[sec],counts[sec])
    check(src==version(),'Code changed')
    path=HERE/('weights-'+mode+'.json')
    with path.open('x',encoding='utf8',newline='\n') as f:
        json.dump(models,f,allow_nan=False,separators=(',',':'))
        f.write('\n')
    save('training-'+mode,dict(mode=mode,source=src,summary=summary,weights=digest(path),
                                sklearn=__version__,walks=311))


if __name__=='__main__':
    import sys
    with threadpool_limits(limits=1):
        main(sys.argv[1])
