"""FF_p1 only. Lock all variants and reference code before any development replay."""
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier,ExtraTreesRegressor
from graph_walker import data,beam,display,pace,freeze
from horizon_policy import policy,fit
from horizon_policy.pace import load
from corridor_alarm import learn as prior
from corridor_alarm.features import describe,targets,expanded
from map_filter.evaluate import read,save,stamp,require
from .outcomes import delayed

HERE=Path(__file__).resolve().parent


def inputs():
    names=['PLAN.md','outcomes.py','learn.py','trial.py','ablate.py','../corridor_alarm/lock.json',
        '../corridor_alarm/report.json','../horizon_policy/trial.py']
    return dict(parent=prior.inputs(),source={k:stamp(HERE/k) for k in names})


def forest(x,y,w):
    return ExtraTreesRegressor(n_estimators=128,max_depth=9,min_samples_leaf=12,max_features=.7,
                 random_state=20261227,n_jobs=1).fit(x,y,sample_weight=w)


def train():
    version=inputs()
    old=read(prior.HERE/'lock.json')
    require(version['parent']==old['source'],'Previous inputs')
    speeds=[load(i) for i in range(5)]
    paths=display.Paths(beam.development())
    risk,options,extra=[],[],[]
    totals=Counter()
    for n,(fold,obs,y) in enumerate(data.load_development(),1):
        values=pace.prepare(obs)
        speed=pace.speed(values,speeds[fold])
        record=policy.records(paths,values,speed)
        z=describe(paths,record,values,speed)
        index,label=targets(paths,record,values,y,4)
        if len(index):
            risk.append((z[index],label,np.full(len(index),1./len(index))))
        oldrows=list(fit.pairs(paths,record,values[0],values[2],speed,y))
        lookup={id(x):i for i,x in enumerate(record[2])}
        gains={}
        for x,adv,before,after in oldrows:
            gains[id(x)]=adv
            plus=expanded(x,z[lookup[id(x)]])
            options.append((x,adv,np.full(len(x),1./len(oldrows)/len(x)),plus,prior.effect(before,after)))
        complete=delayed(paths,record,values,speed,y,totals)
        totals.update(walks=1,completeWalks=int(bool(complete)),trainingMarks=int(y.use.sum()),
                      existing=len(oldrows))
        for x,benefit in complete:
            np.testing.assert_allclose(benefit[:,0],gains[id(x)],rtol=0.,atol=1.e-10)
            extra.append((x,benefit,np.full(len(x),1./len(complete)/len(x))))
        if n%10==0:print('Training',n,flush=True)
    require((totals['walks'],totals['trainingMarks'],totals['existing'])==(42,921,919),'Input count')
    require(totals['options']==totals['atFirst']+totals['later']+totals['censored'],'Rejoin')
    require(totals['marks']+totals['tailMarks']+totals['incompleteMarks']==919,'Eligibility')
    require(totals['options']+totals['tailOptions']+totals['incompleteOptions']==11837,'Option count')
    models={}
    a,b,w=(np.concatenate(k) for k in zip(*risk))
    models['short']=ExtraTreesClassifier(n_estimators=192,max_depth=8,min_samples_leaf=8,max_features=.55,
            random_state=271227,n_jobs=1).fit(a,b,sample_weight=prior.weights(b,w))
    x,adv,w,plus,out=(np.concatenate(k) for k in zip(*options))
    models['old']=forest(x,adv,w)
    models['direct']=ExtraTreesRegressor(n_estimators=160,max_depth=9,min_samples_leaf=12,max_features=.6,
            random_state=271227,n_jobs=1).fit(plus,out,sample_weight=w)
    for key,m in models.items():
        require(freeze.digest(m)==old['weights'][key],'Prior weights '+key)
    x,y,w=(np.concatenate(k) for k in zip(*extra))
    require(np.isclose(w.sum(),totals['completeWalks']) and np.isfinite(y).all(),'Training weights')
    models['first']=forest(x,y[:,0],w)
    models['three']=forest(x,y@np.array([.5,.3,.2]),w)
    require(version==inputs(),'Training inputs changed')
    save(HERE/'lock.json',dict(version=version,counts=totals,trees={k:freeze.digest(v) for k,v in models.items()}))
    print('Frozen before validation',totals,flush=True)
    return models
