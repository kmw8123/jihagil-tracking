"""Optimise whole walks, then fix the display scale by holding out training sites."""
from collections import Counter
import time
from threadpoolctl import threadpool_limits
import numpy as np
from magnetic_path.fit import motion,grade
from . import prepare,network as net,KINDS,SITES,FACTORS,read,stamp,save,check


def version():
    return stamp('network.py screen.py fit.py train-phone.json train-research.json '
                 '../magnetic_path/fit.py ../coast_choice/fit.py ../future_risk/held.json')|(
                 prepare.version('phone',True)|prepare.version('research',True))


def load():
    rows={}
    for mode in KINDS:
        for site,i,w in prepare.walks(mode,True):
            rows.setdefault((site,mode),[]).append(w)
    return rows


def training_weights(rows,skip):
    pool=[]
    for (s,k),data in rows.items():
        if s==skip:
            continue
        count=sum(int(w['same'].sum()) for w in data)
        check(count>0,'No training supervision')
        pool.extend((s,k,w,1./count) for w in data)
    check(pool and all(s!=skip for s,k,w,p in pool),'Site overlap')
    scale=len(pool)/len({(s,k) for s,k,w,p in pool})
    return [(w,p*scale) for s,k,w,p in pool]


def train(rows,skip):
    start=time.monotonic()
    pool=training_weights(rows,skip)
    p=net.init()
    zeros=lambda:{k:np.zeros_like(v) for k,v in p.items()}
    mom,sq=zeros(),zeros()
    rng=np.random.default_rng(net.SEED)
    step=0
    history=[]
    for epoch in range(net.EPOCHS):
        value=0.
        order=rng.permutation(len(pool))
        for b in range(0,len(order),18):
            part=order[b:b+18]
            g=zeros()
            for j in part:
                w,scale=pool[j]
                loss,grad=net.gradient(p,w)
                value+=loss*scale
                for k in g:
                    g[k]+=grad[k]*(scale/len(part))
            step+=1
            lr=.015*(.5+.5*(1.-epoch/net.EPOCHS))
            for k in g:
                mom[k]=.9*mom[k]+.1*g[k]
                sq[k]=.995*sq[k]+.005*g[k]**2
                p[k]-=lr*mom[k]/(1.-.9**step)/(np.sqrt(sq[k]/(1.-.995**step))+1.e-7)
                if k in ('w','head'):
                    p[k]*=1.-lr*.0008
        history.append(round(value/len(pool),9))
        check(np.isfinite(value) and all(np.isfinite(t).all() for t in p.values()),'Nonfinite weights')
        if epoch in (0,net.EPOCHS-1):
            print('held',skip,epoch+1,history[-1],round(time.monotonic()-start,1),flush=True)
    return p,history


def choose(folds):
    def key(f):
        a=[folds[k][s][str(f)] for k in KINDS for s in SITES]
        return tuple(sum(sign*r[metric]/r[denom] for r in a) for metric,sign,denom in
                    (('pass5',1,'marks'),('loss',-1,'marks'),('pass3',1,'marks'),('reverse',-1,'ticks')))+(-f,)
    return max(FACTORS,key=key)


def main():
    src=version()
    rows=load()
    folds={k:{} for k in KINDS}
    losses={}
    for site in SITES:
        model,losses[site]=train(rows,site)
        for mode in KINDS:
            tally={str(f):Counter() for f in FACTORS}
            for w in rows[site,mode]:
                shift,_=net.forward(model,w)
                for f in FACTORS:
                    out=net.display(w,net.unpack(w),shift,f)
                    c=tally[str(f)]
                    c.update(grade(w['base'],out,w['t'],w['marks'],w['truth']))
                    c.update(motion(w['base'],out))
            folds[mode][site]=tally
            print(site,mode,[c['pass5'] for c in tally.values()],flush=True)
    strength=choose(folds)
    totals={k:{str(f):sum((v[str(f)] for v in folds[k].values()),Counter()) for f in FACTORS} for k in KINDS}
    for k in KINDS:
        base=read('../future_risk/held')['total'][k]
        check(all(totals[k]['0.0'][q]==base[q] for q in ('marks','pass3','pass5')),'Unmatched training baseline')
    p,losses['all']=train(rows,None)
    bank={k:v.tolist() for k,v in p.items()}
    restored={k:np.asarray(v) for k,v in bank.items()}
    for (site,mode),records in rows.items():
        w=records[0]
        np.testing.assert_equal(net.infer(p,w,1.),net.infer(restored,w,1.))
    check(src==version(),'Changed training set')
    save('weights',dict(source=src,strength=strength,model=bank))
    save('fit',dict(source=src|stamp('weights.json'),strength=strength,folds=folds,totals=totals,
                    history=losses,seed=net.SEED,epochs=net.EPOCHS))
    print('strength',strength,[dict(totals[k][str(strength)]) for k in KINDS],flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
