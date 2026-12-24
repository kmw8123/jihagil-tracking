"""Fit on measured marks, select persistence on held buildings of the training partition."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn import __version__
from sklearn.ensemble import HistGradientBoostingClassifier
from survey_mix.fit import serialize
from future_risk import trees
from . import SITES,replay,gate,stamp,save,check


def version():
    return replay.version()|stamp('train.json fit.py gate.py ../survey_mix/fit.py ../future_risk/trees.py')


def main():
    src=version()
    rows={s:[] for s in SITES}
    stats={s:Counter() for s in SITES}
    for s,i,w,r in replay.walks('train'):
        y=w['mark']
        j,ok=gate.at(w['t'],y)
        z=y[1:,3]
        check(np.isin(z,r['levels']).all(),'Missing level')
        rows[s].append((r,j,ok,z))
        stats[s].update(walks=1,points=len(z),used=int(ok.sum()),rows=int(ok.sum()*len(r['levels'])))
    verified=0
    # Independently verify that no held trajectory adds a candidate floor.
    idx=replay.s.ready()
    for s in SITES:
        train=replay.s.load(s,'train',idx)
        for ref,query in replay.groups(train,True):
            available=np.unique(np.concatenate([train[j]['mark'][:,3] for j in ref]))
            for j in query:
                np.testing.assert_array_equal(available,rows[s][j][0]['levels'])
            verified+=1
    check(verified==20,'Incomplete level inventory')
    def block(s):
        a=[]; b=[]
        for r,j,ok,z in rows[s]:
            a.append(r['x'][j[ok]//2].reshape(-1,r['x'].shape[-1]))
            b.append((r['levels'][None,:]==z[ok,None]).ravel())
        return np.concatenate(a),np.concatenate(b)
    blocks={s:block(s) for s in SITES}
    def fit(held):
        x,y=[np.concatenate(a) for a in zip(*(b for s,b in blocks.items() if s!=held),strict=True)]
        check(x.shape==(len(y),56),'Features')
        model=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=9,min_samples_leaf=55,
             learning_rate=.065,l2_regularization=5.,random_state=714330,early_stopping=False)
        return model.fit(x,y)
    summaries={}
    for held in SITES:
        model=fit(held)
        bank=serialize(model,'risk')
        totals={str(c):Counter() for c in gate.OPTIONS}
        for r,j,ok,z in rows[held]:
            p=gate.votes(r,lambda x: trees.predict(bank,x))
            for c in gate.OPTIONS:
                f=gate.infer(r,p,c)
                totals[str(c)].update(points=len(z),floor=int(((f[j]==z)&ok).sum()),**gate.events(f))
        summaries[held]=totals
        print(held,[(k,c['floor'],c['back10']) for k,c in totals.items()],flush=True)
    pooled={str(c):sum([a[str(c)] for a in summaries.values()],Counter()) for c in gate.OPTIONS}
    def objective(c):
        m=pooled[str(c)]
        return (m['floor']-m['back10'],m['floor'],-m['switches'],c)
    chosen=max(gate.OPTIONS,key=objective)
    final=fit(None)
    bank=serialize(final,'risk')
    err=max(float(abs(final.predict_proba(a)[:,1]-trees.predict(bank,a)).max()) for a,b in blocks.values())
    check(err<1.e-11 and version()==src,'Changed model')
    save('weights',dict(source=src,cut=chosen,model=bank))
    save('fit',dict(source=src|stamp('weights.json'),sklearn=__version__,sites=stats,floor_checks=verified,
        total=sum(stats.values(),Counter()),folds=summaries,pooled=pooled,cut=chosen,max_error=err))
    print(chosen,{k:dict(v) for k,v in pooled.items()})


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
