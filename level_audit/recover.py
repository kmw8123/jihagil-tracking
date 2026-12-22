"""Calibrate a persistent level reset for recordings without barometer at start."""
import numpy as np
import json
from .fit import HERE,YEARS,MODES,train_fixes,motion_file,cache,load,checksum,verify,has_pressure
from .hold import confirm

# Require the winner to stay strong for 2, 4, 8, or 16 seconds.
POLICIES=[(1.1,1)]+[(q,h) for q in (.50,.60,.70,.80) for h in (4,8,16,32)]


def reset(f,levels,points,prob,policies):
    # Only activate if the building has a matching vocabulary.
    if not len(levels) or not np.isin(f[np.isfinite(f)],levels).all():
        raise ValueError('Missing level in map')
    p=np.column_stack([prob[:,points[:,2]==k].sum(axis=1) for k in levels])
    threshold,duration=np.array(policies).T
    choice=p.argmax(1)
    score=p.max(1)
    out=np.tile(f,(len(threshold),1))
    age=np.zeros(len(threshold),int)
    cool=0
    last=-1
    prev=-1
    for i,v in enumerate(f):
        if not np.isfinite(v):
            age.fill(0);last=-1
            continue
        j=int(np.searchsorted(levels,v))
        if last<0:
            idx=np.full(len(age),j)
            cool=0
        elif j!=last:
            idx=np.clip(idx+j-last,0,len(levels)-1)
            cool=0
        if choice[i]!=prev or not cool:age.fill(0)
        valid=(score[i]>=threshold)&(idx!=choice[i])
        age[valid]+=1
        age[~valid]=0
        adopt=age>=duration
        idx[adopt]=choice[i]
        age[adopt]=0
        out[:,i]=levels[idx]
        last=j
        prev=choice[i]
        cool+=1
    return out


def count_transitions(f,start):
    x=np.diff(f,axis=-1,prepend=start)
    return np.sum(np.isfinite(x)&(x!=0),axis=-1)


def main():
    cfg=json.loads((HERE/'fit.json').read_text())['training']['absent']
    rows={k:[] for k in MODES}
    for yr in YEARS:
        levels=np.unique(np.concatenate([y[:,3] for y in train_fixes(yr)]))
        for i,y in enumerate(train_fixes(yr)):
            if has_pressure(yr,i):continue
            d=load(motion_file(yr,i))
            z=load(cache(yr,'train',i))
            j=d['t'].searchsorted(y[1:,0],side='right')-1
            for k in MODES:
                pts,p=z['pts_'+k],z[k]
                f=confirm(d['start'][3],d['prior'][:,2],pts,p,cfg[k]['selected']['policy'])
                r=reset(f,levels,pts,p,POLICIES)
                np.testing.assert_array_equal(f,r[0])
                misses=(r[:,j]!=y[1:,3]).sum(1)
                rows[k].append(np.stack([misses,count_transitions(r,d['start'][3])],axis=1))
        print(yr,len(rows['field']),flush=True)
    report={}
    for k in MODES:
        result=np.sum(rows[k],axis=0)
        # Avoid solving sparse marker error by flickering in between markers.
        cap=max(int(result[0,1]),int(1.1*cfg['changes']))
        trials=[dict(policy=list(policy),errors=int(a),switches=int(b))
                for policy,(a,b) in zip(POLICIES,result,strict=True)]
        best=min((q for q in trials if q['switches']<=cap),
                 key=lambda q:(q['errors'],q['switches']))
        report[k]=dict(max_switches=cap,selected=best,trials=trials)
        print(k,best)
    verify(HERE/'recovery.json',dict(training=report,hashes={k:checksum(HERE/k)
                 for k in ('recover.py','fit.json')}))


if __name__=='__main__':main()
