"""After freeze only. Compare interval displacement errors with accumulated errors.
No reference resets, decoding, refitting or model selection here.
"""
from collections import defaultdict
import numpy as np
from .run import read,key,sha
from .source import EVAL,files,view,label,HERE,save_json,check
from tracking.train import xy

def run():
    sealed=read(HERE/'sealed.json')['hashes']
    groups=defaultdict(list)
    for site,f in files(EVAL):
        y=label(f)
        src=key(site,f)
        check(sha(src)==sealed[src.name],'Unsealed')
        w=view(site,f)
        p=w['p']
        check(not np.any((p<=0)&np.isfinite(p)),'Out of range pressure')
        with np.load(src) as z:
            t=z['t']
            j=t.searchsorted(y[1:,0],side='right')-1
            check((j>=0).all() and (y[1:,0]-t[j]<=.501).all(),'Stale predictions')
            truth=xy(y,y[0,1:3])
            delta=np.diff(y[:,0])
            for k in ['learned','learned_static']:
                est=np.vstack([[0,0,w['start'][3]],z[k][j]])
                drift=est[:,:2]-truth
                dist=np.linalg.norm(drift[1:],axis=1)
                direction=np.linalg.norm(np.diff(drift,axis=0),axis=1)
                right=(est[1:,2]==y[1:,3])
                age=y[1:,0]-y[0,0]
                for tag,mask in {'all':age>=0,'first60':age<=60,'after60':age>60,
                                 'after300':age>300,'short_flat':(delta>0)&(delta<=10)&(np.diff(y[:,3])==0),
                                 'no_pressure':np.full(len(age),not np.isfinite(p).any())}.items():
                    groups[k,tag].append(np.c_[dist,right,direction][mask])
    output=defaultdict(dict)
    for (k,tag),rows in groups.items():
        dist,fl,local=np.vstack(rows).T
        output[k][tag]=dict(n=len(dist),hit5=int(((fl==1)&(dist<=5)).sum()),
           horizontal5=int((dist<=5).sum()),floor=int(fl.sum()),delta5=int((local<=5).sum()),
           median_disp_error=round(float(np.median(local)),3),median_position_error=round(float(np.median(dist)),3))
    save_json(HERE/'drift.json',dict(output))
    for k in output:print(k,output[k]['short_flat'],output[k]['after60'])
if __name__=='__main__':run()
