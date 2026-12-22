"""Transfer the Seoul pair scores to the same IPIN development routes.

No RF registry, grid, user data or weights leave the local computer.
"""
import argparse
import json
from collections import Counter
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from passage_match.train import YEARS
from .transfer_data import gather,training_pairs,observe,current_ticks,attributes
from .transfer_train import hashfile
from .transfer_eval import score_walk,summary,pm,HERE
from .transfer_fusion import load_map,weights,apply,estimate
from .importer import ROOT

SITES=('gangnam','ddp')
SOURCE=('station_transfer','transfer_data','transfer_fusion','transfer_eval','model','split','run')


def read(name):
    return json.loads((ROOT/(name+'.json')).read_text('utf8'))


def pairs():
    x,y=[],[]
    expected=read('walking-fit')['training']
    for year in YEARS:
        xx,yy=zip(*training_pairs(*gather(year)))
        x.append(np.vstack(xx))
        y.append(np.concatenate(yy))
        if len(y[-1])!=expected[year]['cross_fitted_pairs']:
            raise ValueError('Different radio training data')
        print('train',year,len(y[-1]),flush=True)
    np.savez(ROOT/'station-pairs.npz',x=np.vstack(x),y=np.concatenate(y))


def station_models():
    m=[]
    hashes={}
    for site in SITES:
        path=ROOT/(site+'-day.joblib')
        record=read(site+'-day')
        hashes[site]=hashfile(path)
        if (hashes[site]!=record['weights_sha256'] or record['schema']['site']!=site
            or record['split']['protocol']!='day'):
            raise ValueError('Unverified local training bundle')
        m.append(joblib.load(path)['model'])
    return m,hashes


def mean_score(stations,x):
    # Fixed equal contributions, determined before evaluating the walks.
    return np.mean([m.predict(x) for m in stations],axis=0)


def fit(stations):
    with np.load(ROOT/'station-pairs.npz',allow_pickle=False) as data:
        x,y=data['x'],data['y']
    if len(x)!=96460 or len(y)!=len(x):
        raise ValueError('Unexpected training data')
    model=HistGradientBoostingRegressor(max_iter=90,max_leaf_nodes=15,min_samples_leaf=32,
                l2_regularization=3.,learning_rate=.09,early_stopping=False,random_state=71420)
    model.fit(np.column_stack((x,mean_score(stations,x))),y)
    path=ROOT/'station-pairs.joblib'
    joblib.dump(model,path,compress=3)
    return model,hashfile(path)


def votes(job,ev,t,stations,combined):
    ticks,sel=current_ticks(t,ev.t)
    out={name:np.full((len(t),4),np.nan) for name in ('local','stations_only','augmented')}
    if len(ticks):
        keys,atlas=load_map(job[0])
        for block,cos,loc,x in attributes(atlas,ev.signal(keys).take(sel)):
            raw=x.reshape(-1,x.shape[-1])
            prior=mean_score(stations,raw)
            both=combined.predict(np.column_stack((raw,prior)))
            control=weights()['local'].predict(raw)
            for k,p in zip(out,(control,prior,both),strict=True):
                out[k][ticks[block]]=estimate(cos,loc,p)
    return out,len(ticks)


def replay(job,mode,stations,combined):
    d=pm.load(pm.cache(job,mode))
    q=pm.load(pm.output(job,mode))
    saved=pm.load(pm.final_file(job,mode))
    ev=observe(job,mode,d['start'][0])
    obs,n=votes(job,ev,d['t'],stations,combined)
    if mode=='none' and n or mode=='sparse' and (np.diff(ev.t)<29.99999).any():
        raise ValueError('Invalid radio masking')
    base=saved['screen']
    views={'baseline':base}
    for name,fix in obs.items():
        target=apply(d['prior'],d['active'],saved['target'],d['take'],fix)
        screen=pm.display(d,q,target,policy='momentum')
        if mode=='full':
            screen=pm.corrected(job,d,screen)
        if mode=='none':
            np.testing.assert_allclose(screen,base,atol=1.e-6,rtol=0.,equal_nan=True)
        if (np.linalg.norm(np.diff(screen[:,:2],axis=0),axis=1)>1.50001).any():
            raise ValueError('Display speed limit')
        views[name]=screen
    return score_walk(job,d,views),n,len(base)


def evaluate():
    stations,hashes=station_models()
    combined,signature=fit(stations)
    sources={k:hashfile(HERE/(k+'.py')) for k in SOURCE}
    old=read('walking-aggregate')['modes']
    result=dict(credit='NIA AI Hub 71420 Gangnam and DDP and IPIN development walks',
                score_models=hashes,combined_model=signature,source_sha256=sources,modes={})
    for mode in pm.MODES:
        data=[]
        counts=Counter()
        for job in pm.jobs():
            r,n,t=replay(job,mode,stations,combined)
            data.append(r)
            counts.update(walks=1,scans=n,ticks=t)
        full=summary(data)
        hands=summary([r for r in data if r[0][0] in ('2018','2019')])
        if any(old[mode]['exposure'][k]!=v for k,v in counts.items()):
            raise ValueError('Different radio exposure')
        for key in ('baseline','local'):
            for label,score in (('all',full),('hand_protocol',hands)):
                if score[key]!=old[mode]['scores'][label][key]:
                    raise ValueError('Different comparison condition')
        result['modes'][mode]=dict(scores=full,hand_protocol=hands,exposure=counts)
        for k,v in full.items():
            print(mode,k,v['pass3'],v['pass5'],v['floor_count'],v['changes_joint'],flush=True)
    if any(hashfile(HERE/(k+'.py'))!=v for k,v in sources.items()):
        raise ValueError('Replay source changed')
    (ROOT/'station-transfer.json').write_text(json.dumps(result,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['pairs','evaluate'])
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        (pairs if args.stage=='pairs' else evaluate)()
