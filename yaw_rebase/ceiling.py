"""Offline marker-hit ceilings. Never emit fitted angles, gains or trajectories."""
import json
from collections import Counter,defaultdict
from hashlib import sha256
import numpy as np
from threadpoolctl import threadpool_limits
from .model import Atlas,clock
from .diagnostic import SLOPE,match,max_rotation
from .run import load,digest,jobs,paths,sha,save,ROOT,HERE,check,xy


def single_scale(p,y,r=5.,lo=.75,hi=1.30):
    """Maximum overlap of feasible scalar intervals with fixed bearing."""
    check(p.shape==y.shape and p.ndim==1 and 0<lo<=hi and r>0,'Scalar support')
    usable=abs(p)>1.e-10
    center=y[usable]/p[usable]
    radius=r/abs(p[usable])
    width=np.sqrt(np.maximum(0.,radius**2-center.imag**2))
    values=np.clip(np.r_[lo,hi,center.real-width,center.real+width],lo,hi)
    return int((abs(values[:,None]*p-y)<=r+1.e-7).sum(1).max())


def similarity(p,y,r=5.,lo=.75,hi=1.3):
    """Each valid complex correction is inside a disk and a closed annulus."""
    check(p.shape==y.shape and p.ndim==1 and 0<lo<=hi and r>0 and
          np.isfinite(p).all() and np.isfinite(y).all(),'Disk support')
    use=abs(p)>1.e-10
    center=y[use]/p[use]
    radius=r/abs(p[use])
    keep=(abs(center)+radius>=lo-1.e-8)&(abs(center)-radius<=hi+1.e-8)
    # Every non-empty common region contains a circle crossing or a representative
    # of a contained circle. Include both annulus boundaries and all radial extrema.
    c=np.r_[center[keep],0j,0j]
    rad=np.r_[radius[keep],lo,hi]
    i,j=np.triu_indices(len(c),1)
    d=abs(c[j]-c[i])
    pair=(d>1.e-12)&(d<=rad[i]+rad[j]+1.e-9)&(d>=abs(rad[i]-rad[j])-1.e-9)
    i,j,d=i[pair],j[pair],d[pair]
    a=(rad[i]**2-rad[j]**2+d**2)/(2*d)
    width=np.sqrt(np.maximum(0.,rad[i]**2-a**2))
    u=(c[j]-c[i])/d
    candidates=np.r_[lo,hi,c,c+rad,c-rad,c[i]+u*(a+1j*width),c[i]+u*(a-1j*width)]
    z=candidates[(abs(candidates)>=lo-1.e-8)&(abs(candidates)<=hi+1.e-8)]
    return int(np.max((abs(p*z[:,None]-y)<=r+1.e-7).sum(1)))


def bounds(v,off,ix,y):
    paths=np.cumsum(v*np.exp(1j*np.deg2rad(SLOPE[:,None])*clock(v)),axis=1)[:,ix]
    raw=paths[len(paths)//2]
    q=raw*off[ix]
    fixed=similarity(raw,y)
    yaw=max_rotation(raw,y,5.)
    best=rotate=0
    for path in paths:
        if best<len(y):
            best=max(best,similarity(path,y))
        if rotate<len(y):
            rotate=max(rotate,max_rotation(path,y,5.))
    check(yaw<=fixed<=best and yaw<=rotate<=best,'Incomplete nested family')
    delta=np.diff(np.r_[0j,raw])
    displacement=np.diff(np.r_[0j,y])
    return Counter(walks=1,marks=len(y),eligible_scale=int(((abs(delta)>=3)&(abs(displacement)>=3)).any()),
                   fixed_rotation=yaw,scale_alone=single_scale(q,y),rotation_scale=fixed,
                   rotation_drift=rotate,rotation_scale_drift=best)


def signature():
    files=('yaw_rebase/BOUNDS.md','yaw_rebase/ceiling.py','yaw_rebase/aggregate.json')
    lock=json.loads((HERE/'aggregate.json').read_text('utf8'))['source']
    check(all(sha(ROOT/k)==v for k,v in lock.items()),'Source ledger')
    return {**lock,**{k:sha(ROOT/k) for k in files}}


def main():
    src=signature()
    old=json.loads((HERE/'aggregate.json').read_text('utf8'))
    record=json.loads((HERE/'training.json').read_text('utf8'))
    saved=json.loads((HERE/'frozen.json').read_text('utf8'))
    with np.load(ROOT/'models/ipin2025/speed.npz',allow_pickle=False) as f:
        speed=dict(f)
    training={}
    data={}
    reports={}
    for part in ('train','validation'):
        h=sha256()
        for job in jobs(part):
            t,s,v,absent=load(job,speed,h,False)
            if part=='train':
                with np.load(paths(job)[0],allow_pickle=False) as f:
                    training[job]=f['POSI']
                digest(h,training[job])
            data[job]=(v,s,t,absent)
            if not job[2]:
                print('Checked',part,job[0],flush=True)
        check(h.hexdigest()==(record['training_inputs'] if part=='train' else saved['development_sensors']),
              'Different masked inputs')
    atlas=Atlas(training)
    label_hash=sha256()
    for part,name in (('train','training'),('validation','development')):
        metrics=defaultdict(Counter)
        for job in jobs(part):
            v,s,t,absent=data[job]
            off=atlas.offset(job,s,v)
            if part=='train':
                y=training[job]
            else:
                with np.load(paths(job)[0],allow_pickle=False) as f:
                    y=f['POSI']
                digest(label_hash,y)
            np.testing.assert_array_equal(y[0],s)
            pts=xy(y[1:],s[1:3])
            row=bounds(v,off,match(t,y[:,0]),pts[:,0]+1j*pts[:,1])
            metrics['natural' if absent else 'masked'].update(row)
        for k,r in metrics.items():
            a=old[name][k]
            check(r['fixed_rotation']==a['ceiling']['single_rotation_5'] and
                  r['marks']==a['marks'] and r['walks']==a['walks'],'Comparison mismatch')
        reports[name]=dict(metrics)
        print(name,dict(metrics),flush=True)
    check(label_hash.hexdigest()==old['scoring_inputs'] and signature()==src,'Changed scores')
    save('ceiling.json',dict(source=src,training_inputs=record['training_inputs'],
         development_sensors=saved['development_sensors'],scoring_inputs=label_hash.hexdigest(),**reports))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
