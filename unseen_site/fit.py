"""Train and select without opening any row from the target buildings."""
import hashlib
import numpy as np
from . import model
from .source import TRAIN,VAL,HERE,files,label,view,save_json
from .metrics import score,stats

def code():
    return {name:hashlib.sha256((HERE/name).read_bytes()).hexdigest()
            for name in ('PLAN.md','model.py','source.py','metrics.py','fit.py')}
def digest(net):
    return hashlib.sha256(b''.join(k.encode()+np.asarray(net[k]).tobytes() for k in sorted(net))).hexdigest()
def fit():
    sessions=[(view(s,p),label(p)) for s,p in files(VAL)]
    def grade(net,a):
        return stats([score(w['t'],model.predict(w,net,a),y) for w,y in sessions])
    results={'constant':grade(None,.25)}
    best=None
    for epoch,(net,info) in zip((12,30,60),model.train(),strict=True):
        for alpha in (.25,.05):
            key=f'{epoch}-{alpha}'
            q=grade(net,alpha)
            results[key]=q
            print(key,q['hit5'],q['hit3'],q['median_m'],flush=True)
            rank=(q['hit5'],q['hit3'],-q['median_m'])
            if best is None or rank>best[0]:
                best=(rank,key,net,alpha)
    _,key,net,alpha=best
    params={k:dict(dtype=str(v.dtype),data=v.tolist()) for k,v in net.items()}
    save_json(HERE/'weights.json',params)
    lock=dict(inputs=code(),train=TRAIN,val=VAL,info=info,model_hash=digest(net),
              selected=key,alpha=alpha,validation=results)
    save_json(HERE/'fit.json',lock)
    print('selected',key,info,'baseline',results['constant'],flush=True)
if __name__=='__main__':fit()
