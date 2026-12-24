"""Streaming anchor consensus with the previous display as a competing hypothesis."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
from route_transfer.online import cap
from temporal_vote import landing
from . import bank,fit,LOCAL,check,stamp,digest,save,read

ARMS=('previous','generic','local','blend','reactive')


def version():
    return stamp('DISPLAY.md weights.json replay.py ../temporal_vote/landing-freeze.json '
                 '../temporal_vote/landing.py ../route_transfer/online.py')


def consensus(d,s,b,reactive):
    f=d['level']
    start=fit.reset(f)
    u=d['v'].cumsum()[::2]
    z=d['z']-u[:,None]
    prior=b[::2,0]+1j*b[::2,1]-u
    k=np.arange(len(z))[:,None]-np.arange(4)
    active=2*k>=start[::2,None]
    j=k.clip(0)
    valid=d['ok'][j]&active[:,:,None]
    strength=np.where(valid,s[j],0.)
    dist=abs(z[:,:,None,None]-z[j][:,None,:,:])
    near=np.where(dist<=3.5,strength[:,None,:,:],0.)
    power=near.max(3)
    align=power.mean(2)
    far=np.where(dist>6.,strength[:,None,:,:],0.).max(3).mean(2)
    same=abs(z[j]-prior[:,None,None])
    compete=(strength/(1.+(same/3.)**2)).max(2).mean(1)
    votes,cut,gap=(2,.35,.05) if reactive else (3,.46,.10)
    eligible=d['ok']&(s>=cut)&((power>=cut).sum(2)>=votes)&(align>far)&(
             align>compete[:,None]+gap)&((2*j[:,0]-start[::2])[:,None]>=12)
    rank=.45*s+.55*align
    row=np.arange(len(z))
    best=np.where(eligible,rank,-1.).argmax(1)
    # Each second contributes only its strongest agreeing cell.
    a=near[row,best].argmax(2)
    weights=power[row,best]**2
    center=(z[j,a]*weights).sum(1)/weights.sum(1).clip(1e-6)
    return np.where(eligible.any(1),.6*center+.4*z[row,best],np.nan+0j)


def follow(d,b,votes):
    f=d['level']
    u=d['v'].cumsum()
    reset=fit.reset(f)
    out=b.copy()
    pos=None
    for i,r in enumerate(b):
        if reset[i]==i:
            expiry=-1
            shift=0j
        if not np.isfinite(r).all():
            continue
        here=complex(*r[:2])
        if i%2==0 and np.isfinite(votes[i//2]):
            anchor=votes[i//2]
            expiry=i+5
        desired=.70*cap(anchor+u[i]-here,7.) if i<=expiry else 0j
        shift+=cap(.32*(desired-shift),.65)
        if abs(shift)<.01 and not desired:
            shift=0j
        if pos is None:
            pos=here
        else:
            pos+=cap(here+shift-pos,1.5*(i-last))
        last=i
        out[i,:2]=pos.real,pos.imag
    return out


def display(d,b,model):
    np.testing.assert_array_equal(d['level'],b[:,2])
    p=d['score']
    q=fit.predict(model,fit.features(d),d['ok'])
    blend=.5*(p+q)
    out=dict(previous=b)
    for name,score in zip(ARMS[1:],(p,q,blend,blend),strict=True):
        r=follow(d,b,consensus(d,score,b,name=='reactive'))
        np.testing.assert_array_equal(r[0],b[0])
        np.testing.assert_array_equal(r[:,2],b[:,2])
        np.testing.assert_array_equal(np.isfinite(r),np.isfinite(b))
        idx=np.flatnonzero(np.isfinite(r).all(1))
        dist=np.linalg.norm(np.diff(r[idx,:2],axis=0),axis=1)
        check((dist<=1.50001*np.diff(idx)).all(),'Speed limit')
        out[name]=r
    return out


def main():
    src=version()
    sig=bank.st.ready()
    _,models=bank.infer.train.ready()
    scorer=fit.load()
    idx={}
    current=None
    for s,i,ref,paths in landing.frozen():
        if current!=s:
            current=s
            atlas=bank.field.build(bank.st.training(s,sig))
        w=bank.st.load(s,bank.st.codes(s,'validation')[i],sig)
        check(not {'mark','z','POSI'}&set(w),'Labels present')
        b=paths['protected']
        obs={k:w[k] for k in bank.SENSOR}
        np.testing.assert_array_equal(obs['t'],ref['t'])
        n=len(b)//2
        d=bank.grid(obs,b[:,2],atlas,models['joint'])
        cut=bank.grid(bank.cut(obs,n),b[:n,2],atlas,models['joint'])
        bank.check_cut(cut,d,n)
        views=display(d,b,scorer)
        for tag,r in display(cut,b[:n],scorer).items():
            np.testing.assert_allclose(views[tag][:n],r,atol=1e-7,rtol=0.,equal_nan=True)
        file=LOCAL/f'view-{s}-{i}.npz'
        idx[file.name]=bank.store(file,dict(t=d['t'],origin=ref['origin'],**views))
        print(s,i,len(b),[int((np.linalg.norm(a[:,:2]-b[:,:2],axis=1)>.1).sum())
                         for a in views.values()],flush=True)
    check(len(idx)==9 and src==version(),'Replays changed')
    f=LOCAL/'views.json'
    if f.exists():
        check(json.loads(f.read_text('utf8'))==idx,'Prediction drift')
    else:
        f.write_text(json.dumps(idx,sort_keys=True),'utf8')
    save('freeze',dict(source=src,index=digest(f),walks=len(idx),cuts=len(idx)))


def frozen():
    d=read('freeze')
    path=LOCAL/'views.json'
    check(d['source']==version() and digest(path)==d['index'],'Changed replays')
    idx=json.loads(path.read_text('utf8'))
    for s in bank.SITES:
        for i,_ in enumerate(bank.st.codes(s,'validation')):
            f=LOCAL/f'view-{s}-{i}.npz'
            check(digest(f)==idx[f.name],'Prediction changed')
            with np.load(f,allow_pickle=False) as x:
                yield s,i,dict(t=x['t'],origin=x['origin'],base=x['previous']),{k:x[k] for k in ARMS}


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
