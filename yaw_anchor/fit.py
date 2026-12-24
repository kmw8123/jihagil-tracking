"""Calibrate candidate likelihoods on other measured walks, leaving sites out for diagnostics."""
from collections import Counter
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn import __version__
from threadpoolctl import threadpool_limits
from survey_mix.survey import folds
from survey_mix.fit import serialize
from future_risk import trees
from signal_sequence import prepare as p
from . import check,read,save,stamp,digest,packets,radio,sensors,SITES


def version():
    return sensors.version()|packets.version()|stamp('inputs.json packets.json fit.py radio.py '
      '../future_risk/trees.py ../survey_mix/survey.py ../survey_mix/fit.py ../slot_signal/features.py '
      '../aihub71420/advantage_data.py ../sequence_match/samples.py ../signal_match/score.py')


def references(site,index,keys):
    bank=[]
    for i in range(p.N[site]):
        job=site,'train',i
        path=p.path(job)
        check(digest(path)==keys[path.name],'Stale reference')
        with np.load(path,allow_pickle=False) as d:
            w={k:d[k] for k in ('t','mark','z','v','f')}
        w['packet']=packets.load(job,index)
        bank.append(w)
    return bank


def train_rows(w,bank):
    y=w['mark']
    t=w['t']
    j=y[:,0].searchsorted(t).clip(1,len(y)-1)
    j-=(abs(t-y[j-1,0])<abs(t-y[j,0]))
    lag=abs(y[j,0]-t)
    train=(lag<=1.5)&(j>0)
    for pick,kind,z,levels,x,sim in bank.candidates(w['packet'],t,'full',train):
        # Weak training labels only, within 1.5s of a recorded position.
        loc=w['z'][j[pick]]
        near=abs(z-loc[:,None])<=5.
        correct=near&(levels==y[j[pick],3,None])
        weight=1./(1.+lag[pick]**2)
        yield x,correct,weight,sim


def fit(blocks,held):
    x,y,d=[np.concatenate(a) for a in zip(*(v[:3] for s,v in blocks.items() if s!=held),strict=True)]
    clf=HistGradientBoostingClassifier(max_iter=76,max_leaf_nodes=10,min_samples_leaf=100,
              learning_rate=.075,l2_regularization=6.,random_state=714365,early_stopping=False)
    w=np.repeat(d,radio.K)
    return clf.fit(x.reshape(-1,radio.WIDTH),y.ravel(),sample_weight=w/w.mean())


def main():
    src=version()
    idx=packets.ready()
    keys=p.ready()
    blocks={}
    stats={}
    for s in SITES:
        rows=references(s,idx,keys)
        chunk=[]
        total=Counter()
        for _,ref,test in folds([w['mark'] for w in rows]):
            bank=radio.Bank([rows[j] for j in ref])
            for i in test:
                chunk.extend(train_rows(rows[i],bank))
            total.update(folds=1,walks=len(test))
        block=tuple(np.concatenate(c) for c in zip(*chunk,strict=True))
        blocks[s]=block
        x,y,d,sim=block
        total.update(scans=len(d),candidates=y.size,positive=int(y.sum()),best=int(y.any(1).sum()))
        stats[s]=total
        print(s,dict(total),flush=True)
    for s,(x,y,d,sim) in blocks.items():
        clf=fit(blocks,s)
        q=clf.predict_proba(x.reshape(-1,radio.WIDTH))[:,1].reshape(y.shape)
        stats[s].update(first=int(y[:,0].sum()),learned=int(y[np.arange(len(y)),q.argmax(1)].sum()))
        print('held',s,stats[s]['first'],stats[s]['learned'],flush=True)
    final=fit(blocks,None)
    network=serialize(final,'risk')
    error=0.
    for x,y,_,_ in blocks.values():
        a=x.reshape(-1,radio.WIDTH)
        error=max(error,float(np.max(abs(trees.predict(network,a)-final.predict_proba(a)[:,1]))))
    check(error<=1.e-11 and src==version() and p.ready()==keys,'Model mismatch')
    save('weights',dict(source=src,sites=stats,total=sum(stats.values(),Counter()),
           sklearn=__version__,model=network,max_diff=error))
    print('trained',dict(sum(stats.values(),Counter())),error,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
