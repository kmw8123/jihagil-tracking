"""Two specialists blended with a learned carrying probability. Never access the sealed people."""
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits
from hashlib import sha256
from lift_walk import stairs,delay
from stair_evidence import learning,study
from stair_evidence.vectors import POSITIONS,require,review,run,signals,digest
from stair_evidence.components import inputs
HERE=Path(__file__).resolve().parent
BEFORE=learning.HERE

def version():
    return dict(base=review.stamp(BEFORE/'development.json'),plan=review.stamp(HERE/'PLAN.md'),
                method=review.stamp(HERE/'study.py'),prior=study.version())

def gate_weights(u,labels):
    w=np.zeros(len(u))
    for c in range(2):
        q=labels==c
        people,ind,n=np.unique(u[q],return_inverse=True,return_counts=True)
        require(len(people)>1,'Person count')
        w[q]=1./n[ind]/len(people)
    np.testing.assert_allclose(np.bincount(labels,weights=w),np.ones(2))
    return w*len(u)/2.

def training():
    original=review.read(BEFORE/'freeze.json')
    require(original['version']==study.version(),'Frozen input')
    rows,axes,h=signals('train')
    table,key=inputs(rows,axes,'train',h)
    require(original['inputs']==key and h==original['source'],'Train version')
    X,y,people,eligible,initial=learning.matrix(table)
    chosen,folds=learning.hard_negatives(X,y,people,eligible,initial)
    require(folds==original['folds'] and digest(chosen)==original['selectionDigest'],'Mining changed')
    hand=np.concatenate([np.repeat(k==0,len(v)) for _,k,v,_,_ in table])
    take=np.concatenate([np.arange(len(v))%6==0 for _,k,v,_,_ in table])
    target=hand[take].astype('i4')
    weights=gate_weights(people[take],target)
    gate=ExtraTreesClassifier(n_estimators=64,max_depth=12,min_samples_leaf=4,
        max_features=.25,random_state=261226,n_jobs=2)
    gate.fit(X[take],target,sample_weight=weights)
    d=sha256()
    for tree in gate.estimators_:
        for key in ('children_left','children_right','feature','threshold','value'):
            d.update(getattr(tree.tree_,key).tobytes())
    report=dict(assignment=dict(weights=d.hexdigest(),examples=np.bincount(target).tolist()),
                mining=original['selectionDigest'],users=len(set(people)),trainingOnly=True)
    models=[gate]
    for name,pick in [('hand',hand),('pocket',~hand)]:
        model,details=stairs.fit(learning.train_arrays(X,y,people,(initial|chosen)&pick),172)
        print('Expert',name,details['examples'],flush=True)
        models.append(model)
        report[name]=details
    for clf in models:clf.n_jobs=1
    return models,report,set(people)

def mixture(models,x):
    gate,hand,pocket=models
    w=gate.predict_proba(x)[:,1:2]
    p=hand.predict_proba(x)*w+pocket.predict_proba(x)*(1.-w)
    require(np.isfinite(p).all() and np.allclose(p.sum(1),1.),'Invalid probability')
    return p.round(10),w[:,0].round(10)

def evaluate(models,table,hours):
    buckets={p:[] for p in POSITIONS}
    predicted=np.zeros((4,2),int)
    for _,k,v,y,ticks in table:
        p,score=mixture(models,v)
        observed=stairs.alerts(p,ticks)
        cut=len(p)//2
        prefix,w=mixture(models,v[:cut])
        require(np.array_equal(w,score[:cut]) and np.array_equal(p[:cut],prefix),'Future score')
        require(stairs.alerts(prefix,ticks[:cut])==[x for x in observed if x[0]<ticks[cut]],'Future event')
        predicted[k]+=[int(np.sum(score>=.5)),int(np.sum(score<.5))]
        buckets[POSITIONS[k]].append((*stairs.tally(y,observed),delay.reasons(y,observed)))
    result,_=study.summarize(buckets,hours)
    return result,{label:dict(hand=int(a),pocket=int(b)) for label,(a,b) in zip(POSITIONS,predicted,strict=True)}

def accept(a,b):
    def pocket(s):return s['hit']-s['perPosition']['hand']['hit']
    return (b['hit']>=a['hit'] and b['allFour']>=a['allFour'] and pocket(b)>=pocket(a)
        and b['perPosition']['hand']['up']>a['perPosition']['hand']['up'] and b['extra']<=a['extra'])

def main():
    stamp=version()
    models,meta,people=training()
    require(stamp==version(),'Source changed')
    run.save(HERE/'freeze.json',dict(version=stamp,**meta))
    prior=review.read(BEFORE/'development.json')
    rows,axes,h=signals('validation')
    require(not set(w for w,x,y in rows)&people,'Subject overlap')
    table,key=inputs(rows,axes,'validation',h)
    require(key==prior['inputs'] and h==prior['source'],'Validation drift')
    result,positions=evaluate(models,table,sum((len(y)-1)/80 for _,x,y in rows)/3600)
    require(stamp==version(),'Source changed')
    out=dict(placement=positions,combined=result,checks=len(table),developmentReuse=True,
         fieldVerified=False,stationTracks=0,sealedUsersRead=0,training=review.stamp(HERE/'freeze.json'),
         meetsDevelopmentRule=accept(prior['arms']['expanded_axes'],result))
    run.save(HERE/'development.json',out)
    print([result[k] for k in ('hit','allFour','extra','farWalk')],out['meetsDevelopmentRule'])

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
