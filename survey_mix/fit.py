"""Hold the correction target, estimator and evaluation stream fixed; change train geography."""
from collections import Counter
import json
import numpy as np
from history_rank import train as tr
from threadpoolctl import threadpool_limits
from . import survey as s,portable as port,read,save,digest,check,SITES,LOCAL,HERE,stamp

SV=s.sv


def version():
    return s.version()|stamp('survey.json fit.py portable.py ../history_rank/estimator.py '
                '../history_rank/DECISION.md ../history_rank/train.py ../history_rank/fit.json')


def serialize(model,variant):
    result=[]
    for tree, in model._predictors:
        nodes=[]
        for x in tree.nodes:
            if x['is_leaf']:
                nodes.append(float(x['value']))
            else:
                check(not x['is_categorical'],'Numerical inputs required')
                nodes.append([int(x['feature_idx']),float(x['num_threshold']),int(x['left']),int(x['right'])])
        result.append(nodes)
    return dict(format=1,variant=variant,width=model.n_features_in_,
                bias=float(model._baseline_prediction.item()),trees=result)


def fit(data,variant,src):
    factor={'route':(1.,0.),'session':(0.,1.),'mixed':(.5,.5)}[variant]
    rows=[]
    for a,b,c in data:
        for block,weight in zip((a,b,c),(*factor,1.),strict=True):
            if weight and block is not None:
                x,y,w=block
                rows.append((x,y,w*weight))
    x,y,w=[np.concatenate(d) for d in zip(*rows,strict=True)]
    # Keep the same per-pair weight scale across all three estimators.
    model=tr.HistGradientBoostingRegressor(random_state=714352,max_iter=140,learning_rate=.07,
             max_leaf_nodes=16,l2_regularization=4.,min_samples_leaf=75,early_stopping=False)
    model.fit(x,y,sample_weight=w/w.mean())
    doc=serialize(model,variant)
    if variant=='route':
        check(serialize(tr.load(),variant)==doc,'Published reference not reproduced')
    dst=LOCAL/(variant+'.joblib')
    with dst.open('xb') as out:
        tr.joblib.dump(model,out,compress=3)
    file=HERE/('weights-'+variant+'.json')
    with file.open('x',encoding='utf8',newline='\n') as out:
        json.dump(dict(source=src,**doc),out,allow_nan=False,separators=(',',':'))
        out.write('\n')
    sample=x[::max(1,len(x)//2500)]
    np.testing.assert_allclose(port.load(variant).predict(sample),model.predict(sample),rtol=0.,atol=1.e-12)
    print(variant,len(y),file.stat().st_size,flush=True)
    return dict(rows=len(x),checks=len(sample),native=digest(dst),portable=digest(file))


def inputs():
    meta=SV.ready()
    index=s.ready()
    files=SV.rt.p.ready()
    sites={}
    rows=[]
    for site in SITES:
        counts={k:Counter() for k in ('route','session','phone')}
        for i,w in enumerate(SV.rt.p.train(site,files)):
            original=SV.load(site,i,meta['files'])
            alt=s.load(site,i,index)
            for k in ('v','t'):
                for a in (original,alt):
                    np.testing.assert_array_equal(w[k],a[k])
            block=[]
            for key,h in [('route',original),('session',alt),('phone',original)]:
                x,stats=tr.examples(w,h,'phone' if key=='phone' else 'research')
                block.append(x)
                counts[key].update(stats)
            rows.append(tuple(block))
        sites[site]=counts
        print(site,[(k,v['pass5']) for k,v in counts.items()],flush=True)
    check(len(rows)==311 and meta==SV.ready() and index==s.ready() and files==SV.rt.p.ready(),'Cache changed')
    total={k:sum((x[k] for x in sites.values()),Counter()) for k in counts}
    prior=read('../history_rank/fit')['total']
    check(total['route']==prior['research'] and total['phone']==prior['phone']
          and total['session']['marks']==4032,'Counts changed')
    return rows,sites,total


def load(variant):
    check(variant in port.VARIANTS,'Unknown model')
    record=read('fit')
    m=record['models'][variant]
    f=LOCAL/(variant+'.joblib')
    check(record['source']==version() and record['sklearn']==tr.sklearn_version
          and digest(f)==m['native'] and digest(HERE/('weights-'+variant+'.json'))==m['portable'],'Bad weights')
    model=tr.joblib.load(f)
    check(serialize(model,variant)=={k:v for k,v in read('weights-'+variant).items() if k!='source'},
          'Different exported model')
    return model


def main():
    src=version()
    rows,sites,total=inputs()
    models={k:fit(rows,k,src) for k in port.VARIANTS}
    check(src==version(),'Sources changed')
    save('fit',dict(source=src,sites=sites,total=total,models=models,sklearn=tr.sklearn_version))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
