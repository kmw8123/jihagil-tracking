"""Calibrate projected radio fixes against measured IPIN training points, not validation."""
import json
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from passage_match.train import YEARS,load,motion_file
from tracking.train import xy
from .importer import ROOT
from .transfer_data import gather,training_pairs,atlas_for,split_indices
from .transfer_fusion import weights
from .transfer_train import hashfile
from .recent_scans import ranked,features


def detector(pairs,omit):
    # For each site's calibration labels even the pair regressor was fitted elsewhere.
    x,y=(np.concatenate([a[col] for site,a in pairs.items() if site!=omit]) for col in [0,1])
    model={'eulji':weights()['eulji']}
    a=model['eulji'].predict(x)
    for key,f in [('local',x),('augmented',np.column_stack([x,a]))]:
        score=HistGradientBoostingRegressor(max_iter=90,max_leaf_nodes=15,min_samples_leaf=32,
             l2_regularization=3.,learning_rate=.09,early_stopping=False,random_state=71420)
        model[key]=score.fit(f,y)
    return model


def calls(year,rows,marks,models):
    out={'local':[], 'augmented':[]}
    for _,ref,held in split_indices(marks):
        keys,atlas,_=atlas_for(rows,ref)
        for i in held:
            training=load(motion_file(year,int(i)))
            t=training['t']
            ev=rows[i][0]
            ticks,block=ranked(ev,t,keys,atlas,models)
            if not len(ticks):
                continue
            for k,name in enumerate(out):
                z,f,x,good=features(block[k],ticks,training['v'])
                # Labels are opened for loss calculation only after inference for the walk.
                y=marks[i][1:]
                idx=np.searchsorted(t,y[:,0],side='right')-1
                ok=(idx>=0)&(y[:,0]-t[idx]<=.501)&good[idx]
                truth=xy(y,training['origin'])
                distance=abs(z[idx]-(truth[:,0]+1j*truth[:,1]))
                right=(f[idx]==y[:,3])&(distance<=5.)
                out[name].append((x[idx[ok]],right[ok]))
    return {name:tuple(np.concatenate(cols) for cols in zip(*a)) for name,a in out.items()}


def main():
    all_sites={}
    pairs={}
    for yr in YEARS:
        rows,marks=gather(yr)
        all_sites[yr]=rows,marks
        x,y=zip(*training_pairs(rows,marks))
        pairs[yr]=np.vstack(x),np.concatenate(y)
        print('train references',yr,len(marks),flush=True)
    data={}
    for yr in YEARS:
        models=detector(pairs,yr)
        data[yr]=calls(yr,*all_sites[yr],models)
        print('calibration',yr,[(k,len(y),int(y.sum())) for k,(_,y) in data[yr].items()],flush=True)
    models={}
    summary={}
    for name in ('local','augmented'):
        x,y=(np.concatenate([data[s][name][i] for s in YEARS]) for i in range(2))
        reg=HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=7,
                min_samples_leaf=42,learning_rate=.07,l2_regularization=4.,
                early_stopping=False,random_state=71420)
        models[name]=reg.fit(x,y)
        summary[name]={'observed':len(y),'correct':int(y.sum()),'features':x.shape[1]}
    dst=ROOT/'walking-trust.joblib'
    joblib.dump(models,dst,compress=3)
    summary['hash']=hashfile(dst)
    summary['detectors']=hashfile(ROOT/'walking-detectors.joblib')
    (ROOT/'trust-training.json').write_text(json.dumps(summary,indent=2),'utf8')
    print(summary)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
