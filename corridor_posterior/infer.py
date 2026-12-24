"""Score independent candidate neighborhoods. Never access a target or a destination."""
import json
from collections import Counter,deque
import numpy as np
from threadpoolctl import threadpool_limits
from future_risk import trees
from route_transfer.online import cap
from . import fit,inputs,field,read,check,stamp,save,digest,LOCAL,ALL

ARMS=('direct','gentle','persistent')
ROOT=LOCAL/'frozen'


def version():
    return inputs.version()|fit.version()|stamp('POLICY.md infer.py weights.json inputs.json '
           '../route_transfer/online.py')


def choose(x,z,ok,model):
    shape=z.shape
    value=np.full(shape,-1.)
    value[ok]=np.clip(trees.predict(model,x[ok]),0.,1.)
    winner=value.argmax(1)
    ix=np.arange(len(z)),winner
    return z[ix],value[ix],value[ix]-value[:,0]


def adjust(d,proposal,arm):
    check(arm in ARMS,'Display')
    b=d['base']
    out=b.copy()
    n=len(b)
    pos,score,delta=proposal
    check(pos.shape==score.shape==delta.shape==((n+1)//2,),'Proposal schedule')
    now=field.coords(b)
    good,start,u,_=field.parts(d)
    far=arm=='persistent'
    recent=deque(maxlen=5 if far else 3)
    anchor=None
    until=-1
    drawn=None
    last=-1
    offset=0j
    for i,z in enumerate(now):
        if start[i]==i:
            anchor=None
            recent.clear()
            until=-1
            offset=0j
        if not np.isfinite(z):
            continue
        j=i//2
        if good[i] and i%2==0:
            fixed=pos[j]-u[i]
            if arm=='direct':
                anchor=fixed if delta[j]>0. else None
                until=i+1
            else:
                reliable=(score[j]>=(.60 if far else .65) and delta[j]>=(.10 if far else .12))
                recent.append(fixed if reliable else None)
                if reliable:
                    votes=sum(r is not None and abs(r-fixed)<=4. for r in recent)
                    if votes>=(3 if far else 2):
                        anchor=fixed
                        until=i+(6 if far else 1)
        raw=anchor+u[i]-z if anchor is not None and i<=until else 0j
        if arm=='direct':
            offset=raw
        else:
            shift=(.9*cap(raw,35.) if far else .55*cap(raw,6.))
            offset+=cap(.56*(shift-offset),1.15 if far else .65)
            if abs(offset)<.01 and not shift:
                offset=0j
        if drawn is None:
            drawn=z
        else:
            drawn+=cap(z+offset-drawn,1.5*(i-last))
        last=i
        out[i,:2]=(drawn.real,drawn.imag)
    return out


def predict(d,model):
    x,z,ok=field.features(d,np.arange(0,len(d['v']),2))
    p=choose(x,z,ok,model)
    return {k:adjust(d,p,k) for k in ARMS}


def file(mode,s,i):
    return ROOT/inputs.path(mode,s,i).name


def main():
    src=version()
    model=read('weights')
    check(model['source']==fit.version(),'Weight mismatch')
    ROOT.mkdir(exist_ok=True,parents=True)
    check(not ROOT.is_symlink() and not ROOT.is_relative_to(inputs.HERE.parent),'Cache outside repo')
    idx=inputs.ready()
    hashes={}
    total={}
    for mode in ALL:
        stat=Counter()
        for s,i,w in inputs.rows(mode,idx):
            n=len(w['v'])
            m=n//2
            out=predict(field.stream(w,n),model['model'])
            half=predict(field.stream(w,m),model['model'])
            for k,r in out.items():
                np.testing.assert_allclose(r[:m],half[k],atol=1.e-7,rtol=0,equal_nan=True)
                np.testing.assert_array_equal(r[:,2],w['base'][:,2])
                np.testing.assert_array_equal(np.isfinite(r),np.isfinite(w['base']))
                valid=np.flatnonzero(np.isfinite(r).all(1))
                v=abs(np.diff(field.coords(r[valid])))/np.diff(valid)
                check(v.max()<=1.50001,'Speed cap')
            path=file(mode,s,i)
            if path.exists():
                with np.load(path,allow_pickle=False) as a:
                    for k,x in out.items():
                        np.testing.assert_array_equal(a[k],x)
            else:
                np.savez(path,**out)
            hashes[path.name]=digest(path)
            stat.update(walks=1,ticks=n,cuts=1)
        total[mode]=stat
        print(mode,dict(stat),flush=True)
    check(version()==src and idx==inputs.ready(),'Stale forecast')
    f=ROOT/'manifest.json'
    if f.exists():
        check(hashes==json.loads(f.read_text('utf8')),'Replay changed')
    else:
        f.write_text(json.dumps(hashes,sort_keys=True),'utf8')
    save('frozen',dict(source=src,index=digest(f),total=total))


def ready():
    f=ROOT/'manifest.json'
    a=read('frozen')
    check(a['source']==version() and digest(f)==a['index'],'Changed forecast')
    return json.loads(f.read_text('utf8'))


def load(mode,s,i,idx):
    path=file(mode,s,i)
    check(digest(path)==idx[path.name],'Changed path')
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
