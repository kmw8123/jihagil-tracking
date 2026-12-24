"""Streaming event scores at three receiver budgets. No destination or query heading."""
from collections import Counter
import numpy as np
import json
from future_risk import trees
from threadpoolctl import threadpool_limits
from . import fit,radio,packets,sensors,check,read,save,digest,stamp,SITES,LOCAL

MODES=('full','sparse')
ROOT=LOCAL/'anchors'


def version():
    return fit.version()|stamp('weights.json fixes.py')


def gather(bank,w,a,mode):
    n=len(w['t'])
    chunks=[]
    for j,kind,z,f,x,sim in bank.candidates(a,w['t'],mode):
        chunks.append((j,np.full(len(j),kind),z,f,x,sim))
    if not chunks:
        return None
    t,k,z,f,x,sim=[np.concatenate(d) for d in zip(*chunks,strict=True)]
    check(t.min()>=0 and t.max()<n,'RF clock')
    return t,k,z,f,x,sim


def collapse(net,w,d):
    n=len(w['t'])
    point=np.zeros((n,2),complex)
    trust=np.zeros((n,2))
    first=np.zeros((n,2),complex)
    agreement=np.zeros((n,2))
    if d is None:
        return dict(point=point,trust=trust,first=first,agreement=agreement)
    t,k,z,f,x,sim=d
    p=trees.predict(net,x.reshape(-1,radio.WIDTH)).reshape(z.shape)
    wt=np.exp(10.*(sim-sim[:,:1]))*(p+.015)**2
    wt*=np.where(w['f'][t,None]==f,1.,.09)
    wt/=np.maximum(1.e-12,wt.sum(axis=1,keepdims=True))
    nearby=abs(z[:,:,None]-z[:,None,:])
    influence=wt[:,None,:]/(1.+(nearby/4.)**2)
    support=influence.sum(-1)
    row=np.arange(len(t))
    winner=np.argmax(support,axis=1)
    selected=influence[row,winner]
    mass=support[row,winner]
    selected/=mass[:,None]
    point[t,k]=np.sum(z*selected,axis=1)
    first[t,k]=z[:,0]
    agreement[t,k]=mass
    quality=np.sum(p*selected,axis=1)
    same=np.sum((f==w['f'][t,None])*selected,axis=1)
    trust[t,k]=np.where(sim[:,0]>.15,quality*np.sqrt(mass)*(.4+.6*same),0.)
    check(np.isfinite(point).all() and np.isfinite(trust).all() and np.all(trust>=0.),'RF candidates')
    return dict(point=point,trust=trust,first=first,agreement=agreement)


def filename(job,mode):
    check(job[1]=='validation' and mode in MODES,'Development only')
    return ROOT/(mode+'-'+sensors.file(job).name)


def main():
    src=version()
    net=read('weights')
    check(net['source']==fit.version(),'Mismatched classifier')
    net=net['model']
    idx=packets.ready()
    keys=fit.p.ready()
    data=sensors.ready()
    ROOT.mkdir(parents=True,exist_ok=True)
    check(not ROOT.is_symlink(),'External only')
    stats={m:Counter() for m in MODES}
    files={}
    for s in SITES:
        refs=fit.references(s,idx,keys)
        bank=radio.Bank(refs)
        for mode in MODES:
            work=[]
            for job in sensors.jobs('validation'):
                if job[0]!=s:
                    continue
                w=sensors.load(job,data)
                obs=packets.load(job,idx)
                cut=job[2]==0 or w['natural']
                d=gather(bank,w,obs,mode)
                if cut:
                    a=len(w['t'])//2
                    short={k:x[obs['time']<=w['t'][a-1]] for k,x in obs.items()}
                    p=gather(bank,dict(t=w['t'][:a]),short,mode)
                    if p is None:
                        check(d is None or not (d[0]<a).any(),'New observation')
                    else:
                        for u,full in zip(p,d,strict=True):
                            np.testing.assert_array_equal(u,full[d[0]<a])
                work.append((job,w,d,cut))
            # One batch per building for the pointwise tree model.
            n=0
            obs=[]
            for _,w,d,_ in work:
                if d is not None:
                    obs.append((d[0]+n,*d[1:]))
                n+=len(w['t'])
            x=tuple(np.concatenate(d) for d in zip(*obs,strict=True)) if obs else None
            inputs={'t':np.arange(n),'f':np.concatenate([w['f'] for _,w,_,_ in work])}
            signals=collapse(net,inputs,x)
            start=0
            for job,w,d,cut in work:
                n=len(w['t'])
                a={k:v[start:start+n] for k,v in signals.items()}
                start+=n
                if cut:
                    small=collapse(net,w,d)
                    for k,v in a.items():
                        np.testing.assert_allclose(small[k],v,rtol=0.,atol=1.e-12)
                if mode=='sparse':
                    check(not a['trust'][:,1].any(),'Unexpected transmitter')
                f=filename(job,mode)
                if f.exists():
                    with np.load(f,allow_pickle=False) as b:
                        for k,v in a.items():
                            np.testing.assert_array_equal(b[k],v)
                else:
                    np.savez_compressed(f,**a)
                files[f.name]=digest(f)
                stats[mode].update(walks=1,ticks=n,wifi=int((a['trust'][:,0]>0).sum()),
                   ble=int((a['trust'][:,1]>0).sum()),robust=int((a['trust']>.5).sum()),cuts=int(cut))
            print(s,mode,dict(stats[mode]),flush=True)
    f=ROOT/'manifest.json'
    if f.exists():
        check(json.loads(f.read_text('utf8'))==files,'Changed signal manifest')
    else:
        f.write_text(json.dumps(files,sort_keys=True),'utf8')
    check(len(files)==126 and version()==src,'Changed inputs')
    save('fixes',dict(source=src,counts=stats,index=digest(f)))


def ready():
    d=read('fixes')
    f=ROOT/'manifest.json'
    check(version()==d['source'] and digest(f)==d['index'],'RF output')
    return json.loads(f.read_text('utf8'))


def load(job,mode,index):
    f=filename(job,mode)
    check(index[f.name]==digest(f),'Changed event scores')
    with np.load(f,allow_pickle=False) as a:
        return dict(a)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
