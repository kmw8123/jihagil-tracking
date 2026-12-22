"""Learn a magnetic pair score from real IPIN training walks, without Wi-Fi."""
import json
from collections import Counter
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from survey_align.fit import aligned
from aihub71420.advantage_data import sessions
from corridor_bank.crossfit import split_indices
from tracking.train import xy
from .records import YEARS,OUT,HERE,get,manifest,hashfile,train_fixes
from .signature import profile,query,stack,pick

NET=OUT/'magnetic.joblib'
SPLITS=('route','session')


def reference_path(year):
    if year not in YEARS:
        raise ValueError('Training site required')
    return OUT/f'survey-{year}.npz'


def hashes():
    return {k:hashfile(HERE/(k+'.py')) for k in ('train','records','signature')}


def row(d,y):
    v=d['active']
    t=d['t']
    level=d['prior'][:,2]
    # Offline reference survey only. Never use reverse lookup on a live query.
    fwd=profile(v,level,d['mag'],d['valid'])
    reverse_v=np.r_[0j,-v[:0:-1]]
    rev=profile(reverse_v,level[::-1],d['mag'][::-1],d['valid'][::-1])
    backward=pick(rev,slice(None,None,-1))
    _,z,use,w,dt,_=aligned(dict(d,v=v),y)
    # Include one second of density, plus all real noninitial markers.
    i=t.searchsorted(y[1:,0],side='right')-1
    usable=(i>=0)&(y[1:,0]-t[i]<=.501)&(level[i]==y[1:,3])
    i=i[usable]
    truth=xy(y[1:][usable],d['origin'])
    real=truth[:,0]+1j*truth[:,1]
    chosen=use&(dt<=7.)&(level==z[:,2])&(np.arange(len(v))%2==0)
    chosen[i]=True
    pos=z[:,0]+1j*z[:,1]
    pos[i]=real
    w[i]=1.
    banks=[]
    for k,r in enumerate([fwd,backward]):
        take=chosen&r['ready']
        banks.append(dict(pick(r,take),z=pos[take],weight=w[take],mirror=np.full(take.sum(),k)))
    return stack(banks),pick(fwd,i),real


def make(year,inputs):
    markers=list(train_fixes(year))
    data=[row(get((year,'train',i),inputs),y) for i,y in enumerate(markers)]
    archive=stack([a[0] for a in data])
    path=reference_path(year)
    np.savez(path,**archive)
    info=dict(walks=len(data),points=len(archive['z']),sha256=hashfile(path),
              labels=sum(len(y)-1 for y in markers))
    pairs={}
    for key,split in zip(SPLITS,(split_indices,sessions),strict=True):
        counts=Counter()
        blocks=[]
        for _,ref,held in split(markers):
            if len(set(ref)&set(held)):
                raise ValueError('Self match')
            bank=stack([data[j][0] for j in ref])
            q=stack([data[j][1] for j in held])
            truth=np.concatenate([data[j][2] for j in held])
            z,ok,x=query(q,bank)
            distance=abs(z-truth[:,None])
            label=np.exp(-.5*(distance/3.)**2)
            counts.update(eligible=len(z),matches=int(ok.sum()),available=int(ok.any(1).sum()),
                          possible=int(((distance<=5.)&ok).any(1).sum()))
            blocks.append((x[ok],label[ok]))
        info[key]=counts
        pairs[key]=tuple(np.concatenate(a) for a in zip(*blocks))
    print(year,info['walks'],info['points'],info['route']['possible'],info['session']['possible'],flush=True)
    return info,pairs


def fit():
    inputs=manifest()
    data={}
    report={'input':inputs['train'],'source':hashes(),'sites':{}}
    for year in YEARS:
        report['sites'][year],data[year]=make(year,inputs)
    models={}
    for key in SPLITS:
        x,y=(np.concatenate([data[yr][key][k] for yr in YEARS]) for k in (0,1))
        models[key]=HistGradientBoostingRegressor(learning_rate=.085,max_leaf_nodes=15,
            max_iter=75,min_samples_leaf=55,l2_regularization=3.,
            early_stopping=False,random_state=42831).fit(x,y)
        print(key,x.shape,flush=True)
    if hashes()!=report['source']:
        raise ValueError('Training source changed')
    joblib.dump(models,NET,compress=3)
    report['model']=hashfile(NET)
    (OUT/'fit.json').write_text(json.dumps(report,indent=2),'utf8')


def trained():
    report=json.loads((OUT/'fit.json').read_text('utf8'))
    if hashes()!=report['source'] or report['model']!=hashfile(NET):
        raise ValueError('Frozen model mismatch')
    return report,joblib.load(NET)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        fit()
