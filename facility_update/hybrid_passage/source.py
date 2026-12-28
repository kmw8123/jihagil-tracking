"""Build mixed-signal replay inputs in memory. Never write individual errors."""
import json
from hashlib import sha256
import numpy as np
from tracking.train import xy
from unseen_site import source as sc, fit, model


def prepare():
    spec = json.loads((sc.HERE/'fit.json').read_text('utf8'))
    net = {k:np.array(q['data'],dtype=q['dtype']) for k,q in
           json.loads((sc.HERE/'weights.json').read_text('utf8')).items()}
    sc.check(fit.code()==spec['inputs'] and fit.digest(net)==spec['model_hash'], 'Changed base')
    sc.check(spec['train']==sc.TRAIN and spec['val']==sc.VAL,'Changed cohort')
    return net, spec


def rows(cohort, net, spec):
    sc.check(cohort in (sc.TRAIN,sc.EVAL),'Unexpected cohort')
    for site, f in sc.files(cohort):
        w=sc.view(site,f)
        pred=model.predict(w,net,spec['alpha'])
        a=sc.label(f)
        z=xy(a,a[0,1:3])
        j=np.searchsorted(w['t'],a[:,0],side='right')-1
        out=[]
        for i in range(1,len(a)):
            dt=a[i,0]-a[i-1,0]
            if not 2<=dt<=20 or a[i-1,3]!=a[i,3] or j[i-1]<0:continue
            v=complex(*(z[i]-z[i-1]))
            p=complex(*(pred[j[i],:2]-pred[j[i-1],:2]))
            if abs(v)<2 or not np.isfinite(p):continue
            h=w['p'][j[i-1]+1:j[i]+2]
            if len(h)<2 or not np.isfinite(h).all() or min(h)<=0:continue
            k=p/v
            drift=-8434.5*np.log(h/h[0])
            out.append((k,drift))
        yield site,out


def learn(net,spec):
    stats={s:dict(walks=0,usable=0,segments=0) for s in sc.TRAIN}
    ranges={s:[] for s in sc.TRAIN}
    for s,vals in rows(sc.TRAIN,net,spec):
        g=stats[s]
        g['walks']+=1
        g['usable']+=int(bool(vals))
        g['segments']+=len(vals)
        for _,v in vals:
            for k in range(len(v)-8):
                ranges[s].append(np.ptp(v[k:k+9]))
    for s,w in ranges.items():
        sc.check(len(w)>50 and stats[s]['walks']==sc.TRAIN[s],'Insufficient observations')
        stats[s].update(windows=len(w),p90=round(float(np.percentile(w,90)),8))
    limit=float(np.median([v['p90'] for v in stats.values()]))
    return dict(training=stats,limit=limit,model=spec['model_hash'])


def build():
    net,spec=prepare()
    meta=learn(net,spec)
    groups=[]
    summary={s:dict(walks=0,usable=0,segments=0,ticks=0) for s in sc.EVAL}
    for s,vals in rows(sc.EVAL,net,spec):
        g=summary[s]
        g['walks']+=1
        g['usable']+=int(bool(vals))
        if not vals:continue
        bucket=[]
        for k,v in vals:
            g['segments']+=1
            g['ticks']+=len(v)-1
            bucket.append([round(float(k.real),8),round(float(k.imag),8),np.diff(v).round(8).tolist()])
        groups.append(bucket)
    sc.check({s:v['walks'] for s,v in summary.items()}==sc.EVAL,'Changed development')
    sc.check(sum(map(len,groups))==199,'Input count changed')
    meta.update(development=summary,residualHash=sha256(json.dumps(groups,allow_nan=False).encode()).hexdigest())
    return dict(meta=meta,groups=groups)
