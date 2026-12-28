"""Causal diagnostic on two fixed streams. Not an independent test."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import numpy as np
from .ipin import predict as p
from .ipin.score import paired, allocations
from unseen_site.metrics import score,stats

HOME=Path(__file__).parent
def trace(base,anchored,events,sigma):
    out={'fade':base.copy(),'carry':base.copy()}
    last=dict.fromkeys(out)
    active=False
    prev=None
    delta=np.zeros(2)
    for i,(a,b,event) in enumerate(zip(base,anchored,events,strict=True)):
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            for v in out.values(): v[i]=np.nan
            active=False
            prev=None
            last=dict.fromkeys(out)
            continue
        p.check(a[2]==b[2],'Level mismatch')
        z=a[:2]
        if event:
            active=True
            d=0.
        elif active:
            d+=np.linalg.norm(z-prev)
        prev=z
        if not active:
            last=dict.fromkeys(out,z)
            continue
        if d<=2.5: delta=b[:2]-z
        for k,off in (('fade',(b[:2]-z)/(1+(d*sigma/2.5)**2)),('carry',delta)):
            target=z+off
            if last[k] is not None:
                v=target-last[k]
                target=last[k]+v*min(1.,1.5/max(1.e-10,np.linalg.norm(v)))
            out[k][i,:2]=target
            last[k]=target
    return out

def run():
    files=['lifespan.py','lifespan.md','ipin/locked.json','calibration.json']
    lock={k:p.sha(HOME/k) for k in files}
    prior=p.read(HOME/files[-1])['prior']
    factor=np.hypot(prior['speed_log'],prior['angle_rad'])
    signature,items=p.collect(False)
    p.check(signature==p.read(p.HERE/'locked.json'),'Original predictions changed')
    h=sha256()
    for _,_,t,r,e,_ in items:
        args=r['learned_static'],r['stairs'],e
        result=trace(*args,factor)
        n=len(t)//2
        head=trace(*(v[:n] for v in args),factor)
        for key,x in result.items():
            np.testing.assert_array_equal(head[key],x[:n])
            np.testing.assert_array_equal(x[:,2],args[0][:,2])
            h.update(x.tobytes())
        r.update(result)
    doc=dict(development=True,independent=False,field_verified=False,source=lock,stream=h.hexdigest())
    bins=defaultdict(lambda:defaultdict(list))
    for site,f,t,r,e,_ in items:
        y=p.src.label(f)
        q=allocations(t,e,y)
        for name in ['learned_static','stairs','fade','carry']:
            v=score(t,r[name],y)
            for k in ('all',site): bins[name][k].append(v)
            for j,k in enumerate(['no_event','within_10s','after_10s']):
                if (q==j).any(): bins[name][k].append(v[q==j])
    base=bins['learned_static']
    doc['scores']={name:{k:stats(v)|paired(v,base[k]) for k,v in groups.items()} for name,groups in bins.items()}
    for key in ('learned_static','stairs'):
        p.check(doc['scores'][key]['all']==p.read(p.HERE/'summary.json')['scores'][key]['all'],'Baseline drift')
    for name,v in doc['scores'].items():print(name,v['all'],v['within_10s']['hit5'],v['after_10s']['hit5'])
    p.check(lock=={k:p.sha(HOME/k) for k in files},'Source changed')
    path=HOME/'lifespan.json'
    if path.exists():p.check(doc==p.read(path),'Not reproducible')
    else:p.src.save_json(path,doc)

if __name__=='__main__':run()
