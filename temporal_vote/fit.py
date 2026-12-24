"""Held-site diagnostics and final training. No development inputs."""
from collections import Counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from . import network as net,prepare,check,read,stamp,digest,save,HERE,LOCAL,SITES

STREAMS=('session','route','phone')


def version():
    return prepare.version()|stamp('data.json network.py fit.py')


def utility(d):
    return .6*(d<=5.)+.25*(d<=3.)+.15*np.exp(-.5*(d/4.)**2)


def training():
    meta=read('data')
    check(meta['source']==prepare.version(),'Training provenance')
    pairs=sum(v['pairs'] for v in meta['total'].values())
    x=np.empty((pairs,16,28),'f4')
    y=np.empty((pairs,3),'f4')
    weight=np.empty(pairs,'f4')
    sites=np.empty(pairs,int)
    labels={}
    a=0
    for j,s in enumerate(SITES):
        for k in STREAMS:
            f=LOCAL/f'{s}-{k}.npz'
            check(meta['hashes'][f.name]==digest(f),'Training cache')
            with np.load(f,allow_pickle=False) as z:
                n,d,b=z['n'],z['dist'],z['base']
                end=a+len(d)
                check(n.sum()==len(d) and d.ndim==1 and n.shape==b.shape,'Labels')
                candidates=utility(d)
                current=np.repeat(utility(b),n)
                x[a:end]=z['x']
                y[a:end]=np.column_stack([candidates-current,candidates,current])
                weight[a:end]=np.repeat((2. if k=='session' else 1.)/np.maximum(1,n),n)
                sites[a:end]=j
                labels[s,k]=(slice(a,end),n,d,b)
                a=end
    check(a==pairs and np.isfinite(x).all() and np.isfinite(y).all(),'Nonfinite')
    return x,y,weight,sites,labels


def outcome(pred,n,d,b):
    gains=np.full((len(b),13),-np.inf)
    dist=np.full((len(b),13),np.inf)
    mask=np.arange(13)[None]<n[:,None]
    gains[mask]=pred[:,0]
    dist[mask]=d
    ix=np.arange(len(b))
    winner=gains.argmax(1)
    take=gains[ix,winner]>.15
    after=np.where(take,dist[ix,winner],b)
    return Counter(used=len(b),before=int((b<=5.).sum()),after=int((after<=5.).sum()),
            applied=int(take.sum()),gain=int(((b>5.)&(after<=5.)).sum()),
            loss=int(((b<=5.)&(after>5.)).sum()),three=int((after<=3.).sum()))


def main():
    src=version()
    x,y,w,sites,labels=training()
    results={}
    for kind in net.SPECS:
        stats={}
        for j,s in enumerate(SITES):
            model=net.train(kind,x,y,w,np.flatnonzero(sites!=j))
            stats[s]={}
            for k in STREAMS:
                sl,n,d,b=labels[s,k]
                stats[s][k]=outcome(net.predict(kind,model,x[sl]),n,d,b)
            print(kind,s,[r['after'] for r in stats[s].values()],flush=True)
        total={k:sum((stats[s][k] for s in SITES),Counter()) for k in STREAMS}
        model=net.train(kind,x,y,w,np.arange(len(y)))
        dest=HERE/f'{kind}.json'
        doc={'source':src,'kind':kind,'model':net.pack(model)}
        if dest.exists():
            check(read(kind)==doc,'Different model')
        else:
            with dest.open('x',encoding='utf8',newline='\n') as f:
                f.write(json.dumps(doc,separators=(',',':'),allow_nan=False)+'\n')
        portable=net.unpack(kind,read(kind)['model'])
        np.testing.assert_array_equal(net.predict(kind,portable,x),net.predict(kind,model,x))
        results[kind]=dict(sites=stats,total=total)
        print(kind,total,flush=True)
    check(src==version(),'Source changed')
    save('fit',dict(source=src|stamp('now.json time.json'),pairs=len(y),results=results))


def load():
    check(read('fit')['source']==version()|stamp('now.json time.json'),'Stale model')
    return {k:net.unpack(k,read(k)['model']) for k in net.SPECS}


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
