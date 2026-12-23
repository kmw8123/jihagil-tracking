"""Refit with training records and compare all exported predictions with sklearn."""
import sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from survey_mix.fit import serialize
from . import trees,fit,read,save,stamp,check


def main(mode):
    source=fit.version()|stamp('parity.py trees.py training-'+mode+'.json weights-'+mode+'.json')
    models=trees.load(mode)
    data,counts=fit.samples(mode)
    report={}
    for sec,m in models.items():
        x,y,c,g,w=[np.concatenate(v) for v in zip(*(r[1] for r in data[sec]),strict=True)]
        args=dict(random_state=714911,max_iter=72,learning_rate=.065,max_leaf_nodes=9,
                  min_samples_leaf=36,l2_regularization=5.,early_stopping=False)
        risk=HistGradientBoostingClassifier(**args).fit(x,y)
        gain=HistGradientBoostingRegressor(**(args|dict(min_samples_leaf=88))).fit(c,g,sample_weight=w/w.mean())
        report[sec]={}
        for k,model,inputs,ref in [('risk',risk,x,risk.predict_proba(x)[:,1]),('gain',gain,c,gain.predict(c))]:
            check(serialize(model,k)==m[k],'Refit changed')
            diff=abs(ref-trees.predict(m[k],inputs))
            check(diff.max()<1.e-12,'Prediction mismatch')
            report[sec][k]=dict(n=len(ref),max_abs=float(diff.max()))
    check(source==stamp(' '.join(source)),'Sources changed')
    save('parity-'+mode,dict(source=source,mode=mode,checks=report))
    print(mode,report,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
