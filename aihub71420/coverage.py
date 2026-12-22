"""Post-hoc limits of the 24-candidate retrieval step. Labels never choose a fix."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from .model import Signals,encode,fit_atlas
from .importer import ROOT
from .split import partition
from .transfer_train import hashfile


def retrieval(cos,reference,truth):
    width=min(cos.shape[1],24)
    best=np.argpartition(-cos,width-1,axis=1)[:,:width]
    sim=np.take_along_axis(cos,best,axis=1)
    pts=reference[best]
    match=(sim>0)&(pts[:,:,0]==truth[:,None,0])
    d=np.linalg.norm(pts[:,:,1:]-truth[:,None,1:],axis=2)
    return Counter(scans=len(truth),any_match=int((sim>0).any(1).sum()),
        true_zone_retrieved=int(match.any(1).sum()),
        true_zone_first=int(((reference[cos.argmax(1),0]==truth[:,0])&(sim.max(1)>0)).sum()),
        within5_retrieved=int((match&(d<=5.)).any(1).sum()),
        within3_retrieved=int((match&(d<=3.)).any(1).sum()))


def audit(data,s,protocol):
    train,_,test,split=partition(data,protocol)
    atlas=fit_atlas(s.take(train),data['pid'][train],data['points'])
    result=Counter()
    support=[]
    for i in range(0,len(test),384):
        j=test[i:i+384]
        power=s.rssi[j]
        known=power[:,atlas['slots']]
        result['measured_ap_total']+=int(power.nnz)
        result['known_ap_total']+=int(known.nnz)
        support.append(np.diff(known.indptr))
        cos=encode(known)@atlas['atlas'].T
        result.update(retrieval(cos,atlas['xy'],data['points'][data['pid'][j]]))
    if result['scans']!=len(test):
        raise ValueError('Missing test rows')
    result['known_ap_median']=float(np.median(np.concatenate(support)))
    return dict(stats=result,split=split)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('site',choices=('gangnam','ddp'))
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        d=dict(np.load(ROOT/f'{args.site}.npz',allow_pickle=False))
        s=Signals.read(d)
        out=dict(code=hashfile(Path(__file__)))
        for name in ('day','space','device'):
            out[name]=audit(d,s,name)
            print(args.site,name,out[name]['stats'],flush=True)
        (ROOT/f'{args.site}-coverage.json').write_text(json.dumps(out,indent=2),'utf8')
