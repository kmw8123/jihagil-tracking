"""Held-apart validation-building displacement errors for a hybrid stress test.
Never emit sensor traces, times, locations, or individual data in the repository.
"""
import json
import numpy as np
from pathlib import Path
from tracking.train import xy
from unseen_site import source as sc,fit,model

def deviations():
    spec=json.loads((sc.HERE/'fit.json').read_text('utf8'))
    net={k:np.array(q['data'],dtype=q['dtype']) for k,q in json.loads((sc.HERE/'weights.json').read_text('utf8')).items()}
    sc.check(fit.code()==spec['inputs'] and fit.digest(net)==spec['model_hash'],'Model changed')
    out=[]
    for s,f in sc.files(sc.VAL):
        w=sc.view(s,f)
        pred=model.predict(w,net,spec['alpha'])
        a=sc.label(f)
        z=xy(a,a[0,1:3])
        j=np.searchsorted(w['t'],a[:,0],side='right')-1
        group=[]
        for i in range(1,len(a)):
            dt=a[i,0]-a[i-1,0]
            if not 2<=dt<=20 or a[i-1,3]!=a[i,3] or j[i-1]<0:continue
            v=complex(*(z[i]-z[i-1]))
            p=complex(*(pred[j[i],:2]-pred[j[i-1],:2]))
            if abs(v)<2 or not np.isfinite(p):continue
            h=w['p'][j[i-1]+1:j[i]+2]
            # Floor-to-floor pressure cannot be substituted for a flat error.
            if not np.isfinite(h).all() or min(h)<=0:continue
            baro=-8434.5*np.log(h[-1]/h[0])
            ratio=p/v
            group.append([round(float(n),8) for n in [ratio.real,ratio.imag,baro,len(h)-1]])
        if group:out.append(group)
    sc.check(len(out)>0,'Missing independent building residuals')
    return out

if __name__=='__main__':
    print(json.dumps(deviations(),allow_nan=False))
