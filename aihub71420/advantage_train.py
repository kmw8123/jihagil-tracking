"""Fit relative improvement over a proxy using only measured training markers."""
from collections import Counter
from pathlib import Path
import json
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from .advantage_data import train_file,load,YEARS,ROOT,hashfile
from .timing import read
from .transfer_data import train_fixes
from .advantage import features,label
from tracking.train import xy

HERE=Path(__file__).resolve().parent
MODEL=ROOT/'advantage.joblib'
ARMS=('route','session')


def samples(w,y,origin,arm):
    a,ok,x=features(dict(w,fix=w[arm]))
    t=w['t']
    idx=t.searchsorted(y[:,0],side='right')-1
    scr=w['screen'][idx]
    valid=(idx>=0)&(y[:,0]-t[idx]<=.501)&(scr[:,2]==y[:,3])&ok[idx].any(1)
    if not valid.any():
        return None
    ii=idx[valid]
    truth=xy(y[valid],origin)
    z=truth[:,0]+1j*truth[:,1]
    s=scr[valid,0]+1j*scr[valid,1]
    delta=label(s,a[ii],z)
    mask=ok[ii]
    # Each marker has the same total weight even if three actions are available.
    weight=mask/mask.sum(1,keepdims=True)
    return x[ii][mask],delta[mask],weight[mask],len(ii)


def fit(rows):
    x,y,w=(np.concatenate(col) for col in zip(*[a[:3] for a in rows]))
    reg=HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=9,min_samples_leaf=48,
        learning_rate=.075,l2_regularization=4.,early_stopping=False,random_state=71420)
    reg.fit(x,y,sample_weight=w)
    return reg,dict(markers=sum(a[3] for a in rows),actions=len(y),features=x.shape[1],
                    gained=int((y>.5).sum()),lost=int((y<-.5).sum()))


def source():
    return {name:hashfile(HERE/(name+'.py')) for name in ('advantage','advantage_train','advantage_data')}


def main():
    from passage_match.train import motion_file
    sig=source()
    info=read('advantage-data')
    if info['source']!=sig['advantage_data']:
        raise ValueError('Different inputs')
    data={key:[] for key in ARMS}
    counts=Counter()
    for year in YEARS:
        for i,marks in enumerate(train_fixes(year)):
            path=train_file(year,i)
            if hashfile(path)!=info['walks'][path.name]:
                raise ValueError('Training cache changed')
            w=load(path)
            origin=load(motion_file(year,i))['origin']
            for arm in ARMS:
                r=samples(w,marks[1:],origin,arm)
                if r is not None:
                    data[arm].append(r)
            counts.update(walks=1,markers=len(marks)-1,ticks=len(w['t']))
        print(year,dict(counts),flush=True)
    models={}
    sizes={}
    for key,rows in data.items():
        models[key],sizes[key]=fit(rows)
    if counts['walks']!=311 or source()!=sig:
        raise ValueError('Training inputs changed')
    joblib.dump(models,MODEL,compress=3)
    result=dict(source=sig,arms=sizes,total=counts,weights=hashfile(MODEL),
                signal_models=info['models'])
    (ROOT/'advantage-fit.json').write_text(json.dumps(result,indent=2),'utf8')
    print(sizes,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
