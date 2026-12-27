"""Only FF_p1 labels. Reuse leave-one-fold-out numeric speed trees."""
from collections import Counter
from pathlib import Path
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier,ExtraTreesRegressor
from graph_walker import data,freeze,display,pace,beam
from horizon_policy import fit,policy
from horizon_policy.pace import load
from map_filter.evaluate import require,stamp,save,read
from .features import describe,targets,expanded,LOCAL,WIDTH

HERE=Path(__file__).resolve().parent
MODELS={'short':(4,WIDTH),'local':(4,LOCAL),'long':(16,WIDTH)}


def inputs():
    names=['PLAN.md','features.py','learn.py','live.py','evaluate.py','../horizon_policy/lock.json',
           '../horizon_policy/report.json','../graph_walker/dev.py','../graph_walker/data.py',
           '../graph_walker/pace.py','../graph_walker/display.py','../graph_walker/beam.py',
           '../map_filter/evaluate.py','../bearing_axis/walks.py','../corridor_consensus/rank.py']
    return dict(parent=fit.version(),versions=[np.__version__,sklearn.__version__],
                hashes={k:stamp(HERE/k) for k in names})


def weights(y,w):
    require(np.all(np.isin(y,[0,1])) and np.all(np.isfinite(w)) and np.all(w>0),'Labels')
    mass=np.bincount(y,weights=w,minlength=2)
    require(np.all(mass>0),'Single class')
    return w/mass[y]


def effect(before,after):
    # Only measured endpoints can generate a training benefit.
    require(np.isfinite(before) and np.isfinite(after).all(),'Missing endpoint')
    return (after<=5).astype(int)-int(before<=5)


def train():
    original=inputs()
    prev=read(HERE/'../horizon_policy/lock.json')
    require(original['parent']==prev['version'],'Earlier training setup')
    paths=display.Paths(beam.development())
    speeds=[load(i) for i in range(5)]
    coverage=Counter()
    by_horizon={4:[],16:[]}
    options=[]
    for n,(fold,obs,y) in enumerate(data.load_development(),1):
        values=pace.prepare(obs)
        v=pace.speed(values,speeds[fold])
        record=policy.records(paths,values,v)
        risk=describe(paths,record,values,v)
        coverage.update(walks=1,marks=int(y.use.sum()))
        for h,groups in by_horizon.items():
            j,bad=targets(paths,record,values,y,h)
            if len(j):
                groups.append((risk[j],bad,np.full(len(j),1./len(j))))
        rows=list(fit.pairs(paths,record,values[0],values[2],v,y))
        indices={id(x):k for k,x in enumerate(record[2])}
        for x,gain,before,after in rows:
            plus=expanded(x,risk[indices[id(x)]])
            options.append((x,gain,np.full(len(gain),1./len(rows)/len(gain)),plus,effect(before,after)))
        if n%10==0:print('Train',n,flush=True)
    require(coverage==dict(walks=42,marks=921),'Wrong training set')
    fitted={}
    training={}
    for name,(h,width) in MODELS.items():
        a,b,w=(np.concatenate(k) for k in zip(*by_horizon[h]))
        model=ExtraTreesClassifier(n_estimators=192,max_depth=8,min_samples_leaf=8,max_features=.55,
                 random_state=271227,n_jobs=1).fit(a[:,:width],b,sample_weight=weights(b,w))
        fitted[name]=model
        training[name]=dict(walks=len(by_horizon[h]),usable=len(b),failures=int(b.sum()),width=width)
    x,delta,w,plus,target=(np.concatenate(k) for k in zip(*options))
    fitted['old']=ExtraTreesRegressor(n_estimators=128,max_depth=9,min_samples_leaf=12,max_features=.7,
                 random_state=20261227,n_jobs=1).fit(x,delta,sample_weight=w)
    require(freeze.digest(fitted['old'])==prev['trees'],'Reproduction of old ranker')
    fitted['direct']=ExtraTreesRegressor(n_estimators=160,max_depth=9,min_samples_leaf=12,max_features=.6,
                 random_state=271227,n_jobs=1).fit(plus,target,sample_weight=w)
    counts=dict(pairs=len(target),improve=int(sum(target>0)),harm=int(sum(target<0)),
                unchanged=int(sum(target==0)),width=plus.shape[1])
    require(len(target)==prev['training']['pairs'] and original==inputs(),'Training drift')
    save(HERE/'lock.json',dict(source=original,coverage=coverage,training=training,alternatives=counts,
          weights={k:freeze.digest(m) for k,m in fitted.items()}))
    print('Frozen before validation',training,counts,flush=True)
    return fitted
