"""Exploratory whole-station classification and within-region regression.

The regressor predicts a distribution over regions and the joint first moments
of normalized x,y in each region. Never average coordinates across regions.
"""
import json
from pathlib import Path
import argparse
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
from .importer import ROOT
from .model import Signals
from .paired import report
from .split import partition
from .transfer_train import hashfile


def encode_targets(points):
    region=points[:,0]
    zones,idx=np.unique(region,return_inverse=True)
    low=np.stack([points[region==z,1:].min(0) for z in zones])
    high=np.stack([points[region==z,1:].max(0) for z in zones])
    mid=(high+low)*.5
    scale=np.maximum(high-low,1.)
    onehot=np.eye(len(zones))[idx.ravel()]
    offset=(points[:,None,1:]-mid)/scale
    y=np.concatenate((onehot[:,:,None],onehot[:,:,None]*offset),axis=2)
    return y.reshape(len(points),-1),dict(zones=zones,mid=mid,scale=scale)


def decode(pred,meta):
    y=pred.reshape(len(pred),-1,3)
    i=np.arange(len(pred))
    k=y[:,:,0].argmax(1)
    q=y[i,k]
    z=meta['zones'][k]
    local=meta['mid'][k]+meta['scale'][k]*(q[:,1:]/q[:,:1].clip(1.e-9))
    out=np.column_stack((z,local))
    out[q[:,0]<=0]=np.nan
    return out


def design(rssi,mag):
    x=rssi.toarray()
    valid=np.count_nonzero(x>=7.,axis=1)>=2
    field=np.where((mag>1)&(mag<500),mag,0.)
    return np.column_stack((x,field)).astype('f4'),valid


def fit(d,s,tr):
    counts=np.asarray((s.rssi[tr]>0).sum(0)).ravel()
    slots=np.argsort(-counts,kind='stable')[:256]
    slots=slots[counts[slots]>=10]
    x,valid=design(s.rssi[tr][:,slots],s.magnitude[tr])
    rng=np.random.default_rng(71420)
    take=rng.choice(np.flatnonzero(valid),min(40000,int(valid.sum())),replace=False)
    points=d['points'][d['pid'][tr[take]]]
    target,meta=encode_targets(points)
    model=ExtraTreesRegressor(n_estimators=32,max_depth=24,max_features=16,
            min_samples_leaf=4,random_state=71420,n_jobs=1)
    model.fit(x[take],target)
    return dict(estimator=model,slots=slots,geometry=meta,fit_rows=len(points))


def predict(bundle,s,ids):
    output=[]
    for i in range(0,len(ids),2048):
        j=ids[i:i+2048]
        x,ok=design(s.rssi[j][:,bundle['slots']],s.magnitude[j])
        res=decode(bundle['estimator'].predict(x),bundle['geometry'])
        res[~ok]=np.nan
        output.append(res)
    return np.vstack(output)


def accuracy(truth,pred,day):
    # report() expects a named reference. Only expose counts for this extra method.
    raw=report(truth,{'tree':pred},day,baseline='tree')['models']['tree']
    return {key:raw[key]['hits'] for key in ('zone','3m','5m')} | dict(n=len(day),missing=raw['unresolved'])


def evaluate(site,protocol):
    data=dict(np.load(ROOT/f'{site}.npz',allow_pickle=False))
    tr,va,te,split=partition(data,protocol)
    signals=Signals.read(data)
    model=fit(data,signals,tr)
    # Store pseudonyms for the local fitted slots only.
    model['radio']=dict(salt=data['salt'].tobytes(),hashes=data['ap_digest'][model['slots']])
    dst=ROOT/f'{site}-{protocol}-regions.joblib'
    joblib.dump(model,dst,compress=1)
    result=dict(fit_rows=model['fit_rows'],slots=len(model['slots']),split=split,
                model=hashfile(dst),code=hashfile(Path(__file__)))
    for key,j in [('val',va),('test',te)]:
        est=predict(model,signals,j)
        result[key]=accuracy(data['points'][data['pid'][j]],est,data['day'][j])
        print(site,protocol,key,result[key],flush=True)
    dst.with_suffix('.json').write_text(json.dumps(result,indent=2),'utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('site',choices=('gangnam','ddp'))
    parser.add_argument('protocol',choices=('day','space','device'),nargs='+')
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        for name in args.protocol:
            evaluate(args.site,name)
