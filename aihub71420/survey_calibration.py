"""Follow-up on previously surveyed sites, trained entirely inside IPIN train."""
import json
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.ensemble import HistGradientBoostingClassifier
from passage_match.train import YEARS,load,motion_file
from tracking.train import xy
from .trust_train import detector
from .transfer_data import split_indices,training_pairs,gather,atlas_for
from .transfer_train import hashfile
from .recent_scans import ranked,features
from .importer import ROOT


def registered(ground,floor,training):
    # Only a training weight. Never passed to the predictor or computed for deployment.
    xy=training[:,1]+1j*training[:,2]
    right=training[:,0]==floor[:,None]
    return (right&(abs(ground[:,None]-xy)<=.10)).any(1)


def cases(yr,rows,marks,models):
    records={'local':[], 'augmented':[]}
    for _,a,b in split_indices(marks):
        keys,atlas,_=atlas_for(rows,a)
        for i in b:
            d=load(motion_file(yr,int(i)))
            t=d['t']
            ticks,packet=ranked(rows[i][0],t,keys,atlas,models)
            if not len(ticks):continue
            paths=[features(q,ticks,d['v']) for q in packet]
            y=marks[i][1:]
            idx=t.searchsorted(y[:,0],side='right')-1
            true=xy(y,d['origin'])
            truth=true[:,0]+1j*true[:,1]
            known=registered(truth,y[:,3],atlas['xy'])
            for name,(z,f,x,good) in zip(records,paths,strict=True):
                use=(idx>=0)&(y[:,0]-t[idx]<=.501)&good[idx]
                hit=(f[idx]==y[:,3])&(abs(z[idx]-truth)<=5.)
                records[name].append((x[idx[use]],hit[use],known[use]))
    return {k:tuple(np.concatenate(col) for col in zip(*v)) for k,v in records.items()}


def fit(x,y,known):
    if not np.any(known) or known.all():raise ValueError('Both coverage strata needed')
    # Explicit deployment assumption: surveyed service. Keep 10% mass for unmapped cases.
    w=np.where(known,.90/known.mean(),.10/(1.-known.mean()))
    clf=HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=7,min_samples_leaf=42,
             learning_rate=.07,l2_regularization=4.,early_stopping=False,random_state=71420)
    return clf.fit(x,y,sample_weight=w)


def train():
    records={}
    pairs={}
    for yr in YEARS:
        a=gather(yr)
        records[yr]=a
        x,y=zip(*training_pairs(*a))
        pairs[yr]=np.vstack(x),np.concatenate(y)
    data={}
    for yr in YEARS:
        data[yr]=cases(yr,*records[yr],detector(pairs,yr))
        print(yr,'complete',flush=True)
    info={}
    trust={}
    for name in ('local','augmented'):
        x,y,known=(np.concatenate([data[s][name][i] for s in YEARS]) for i in range(3))
        trust[name]=fit(x,y,known)
        info[name]=dict(samples=len(y),positive=int(y.sum()), registered=int(known.sum()),
                        positive_registered=int(y[known].sum()),positive_unregistered=int(y[~known].sum()))
        base=json.loads((ROOT/'trust-training.json').read_text('utf8'))[name]
        if len(y)!=base['observed'] or int(y.sum())!=base['correct']:
            raise ValueError('Training sample mismatch')
    dst=ROOT/'survey-trust.joblib'
    joblib.dump(trust,dst,compress=3)
    info.update(hash=hashfile(dst),detectors=hashfile(ROOT/'walking-detectors.joblib'))
    (ROOT/'survey-trust-fit.json').write_text(json.dumps(info,indent=2),'utf8')
    print(info)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        train()
