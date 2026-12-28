"""Return one uninterrupted relative pressure series to the in-memory simulator."""
from unseen_site import source as sc
import numpy as np
from hashlib import sha256

def profile():
    good=[]
    for site,f in sc.files(sc.EVAL):
        if site!='CAR':continue
        v=sc.view(site,f)
        p=v['p']
        if not np.isfinite(p).all() or not (p>0).all():continue
        y=sc.label(f)
        sc.check(len(set(y[:,3]))==1 and len(y)==75,'Changed reference coverage')
        sc.check(len(v['t'])+1==len(p) and np.allclose(np.diff(v['t']),.5),'Noncontinuous clock')
        ratio=(p/p[0]).round(11)
        good.append(dict(ratio=ratio.tolist(),meta=dict(samples=len(p),points=len(y),
                    metres=round(float(np.ptp(-8434.5*np.log(ratio))),4),
                    fingerprint=sha256(ratio.tobytes()).hexdigest())))
    sc.check(len(good)==1 and good[0]['meta']['samples']==2881,'Source mismatch')
    return good[0]
