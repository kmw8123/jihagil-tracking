from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn import __version__
from sklearn.ensemble import HistGradientBoostingClassifier
from survey_mix.fit import serialize
from future_risk import trees
from . import SITES,replay,gate,joint,stamp,check,save


def version():
    return replay.version()|stamp('train.json FIX.md results.json joint.py confidence.py gate.py '
         '../survey_mix/fit.py ../future_risk/trees.py')


def choose(rows):
    for cut in joint.CUTS[:-1]:
        d=rows[str(cut)]
        if d['used']>=50 and d['pass5']>=.95*d['used']:
            return cut
    return joint.CUTS[-1]


def curve(y,p):
    return {str(c):Counter(used=int((p>=c).sum()),pass5=int(((p>=c)&y).sum())) for c in joint.CUTS}


def main():
    src=version()
    parts={s:[] for s in SITES}
    for s,i,w,r in replay.walks('train'):
        x,z,level=joint.measure(w,r)
        y=w['mark']
        j,ok=gate.at(w['t'],y)
        check(ok.all(),'Missing training sample')
        point,which,_=joint.expand(w,z,level,level)
        valid=(abs(point[j]-w['z'][1:])<=5)&(which[j]==y[1:,3])
        parts[s].append((x[j//2],valid))
    by={s:tuple(np.concatenate(a) for a in zip(*d,strict=True)) for s,d in parts.items()}
    def train(held):
        x,y=[np.concatenate(a) for a in zip(*(b for s,b in by.items() if s!=held),strict=True)]
        m=HistGradientBoostingClassifier(max_iter=75,max_leaf_nodes=8,min_samples_leaf=55,
            l2_regularization=4.,learning_rate=.065,random_state=714332,early_stopping=False)
        return m.fit(x,y)
    folds={}
    checks=[]
    for s,(a,y) in by.items():
        q=train(s).predict_proba(a)[:,1]
        folds[s]=dict(total=len(y),hits=int(y.sum()),curve=curve(y,q))
        checks.append((y,q))
    labels,p=map(np.concatenate,zip(*checks,strict=True))
    check(len(p)==4032,'Training marks')
    pooled=curve(labels,p)
    cut=choose(pooled)
    final=train(None)
    bank=serialize(final,'risk')
    err=max(float(abs(final.predict_proba(a)[:,1]-trees.predict(bank,a)).max()) for a,y in by.values())
    check(err<1.e-11 and version()==src,'Serialization')
    save('confidence',dict(source=src,cut=cut,sklearn=__version__,model=bank,folds=folds,
              pooled=pooled,pass5=int(labels.sum()),marks=len(p),difference=err))
    print(cut,int(labels.sum()),pooled,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
