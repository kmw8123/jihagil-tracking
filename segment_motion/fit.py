"""Train only on real post-start markers from existing cross-fitted surveys."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from history_rank import survey as sv
from . import network as net,features as ft,stamp,save,read,check,HERE,SITES

GRID=(0.,.25,.5,1.)
MODES=('phone','research')


def version():
    return stamp('fit.py MODEL.md features.py network.py __init__.py ../history_rank/survey.json '
                 '../history_rank/survey.py ../signal_sequence/prepare.py ../route_transfer/train.py')


def record(w,h,mode):
    np.testing.assert_array_equal(w['t'],h['t'])
    s,view,z,score=[h[mode+'_'+k] for k in ('s','view','z','q')]
    frame=ft.features(s,view,h['v'],z,score,mode=='research')
    y=w['mark'][1:]
    ids=h['t'].searchsorted(y[:,0],'right')-1
    check((ids>=0).all() and (np.diff(ids)>0).all() and
          (y[:,0]-h['t'][ids]<=.501).all(),'Marker time')
    good=view[ids,2]==y[:,3]
    target=w['z'][1:]
    eligible=frame[3][ids]&good
    offset=(target-ft.point(view)[ids])*frame[2][ids].conj()
    x=frame[0][ids][eligible]
    y=np.column_stack((offset.real,offset.imag))[eligible]
    return (view,frame,ids,target,good),x,y


def samples():
    sig=sv.ready()
    check(sig==dict(files=sig['files'],**read('../history_rank/survey')),'Modified training')
    files=sv.rt.p.ready()
    records=[]
    pairs=[]
    counts={}
    parity=None
    for s in SITES:
        counts[s]=Counter()
        for i,w in enumerate(sv.rt.p.train(s,files)):
            a=sv.load(s,i,sig['files'])
            counts[s].update(walks=1,marks=len(w['z'])-1)
            for mode in MODES:
                r,x,y=record(w,a,mode)
                records.append((s,mode,*r))
                pairs.append((s,x,y))
                counts[s][mode]+=len(y)
                if parity is None:
                    parity=r[1][1]
                np.testing.assert_array_equal(parity,r[1][1])
        print(s,counts[s],flush=True)
    check(sv.ready()==sig and files==sv.rt.p.ready(),'Changed training inputs')
    return records,pairs,counts,parity


def subset(pairs,omit):
    return tuple(np.vstack(q) for q in zip(*((x,y) for s,x,y in pairs if s!=omit),strict=True))


def evaluate(records,site,p):
    values={mode:[Counter() for _ in GRID] for mode in MODES}
    for s,mode,view,frame,ids,target,good in records:
        if s!=site:
            continue
        delta=net.offset(p,frame)
        for weight,c in zip(GRID,values[mode],strict=True):
            out=ft.apply(view,delta,frame[-1],weight)
            if not weight:
                np.testing.assert_allclose(view,out,rtol=0.,atol=1.e-6,equal_nan=True)
            dist=abs(ft.point(out)[ids]-target)
            c.update(n=len(ids),floor=int(good.sum()),p3=int((good&(dist<=3)).sum()),
                     p5=int((good&(dist<=5)).sum()))
    return values


def best(values):
    return GRID[int(np.argmax([20*x['p5']+7*x['p3'] for x in values]))]


def load():
    doc=read('model')
    check(doc['source']==version() and set(doc['strength'])==set(MODES) and
          all(v in GRID for v in doc['strength'].values()),'Stale model')
    return net.decode(doc),doc['strength']


def main():
    src=version()
    check(not (HERE/'model.json').exists(),'Already trained')
    records,pairs,counts,parity=samples()
    total=sum(counts.values(),Counter())
    check(total['walks']==311 and total['marks']==4032,'Training coverage')
    cv={}
    for s in SITES:
        x,y=subset(pairs,s)
        check(len(x)==sum(v[m] for k,v in counts.items() if k!=s for m in MODES),'Fold coverage')
        p,_=net.learn(x,y,parity)
        cv[s]=evaluate(records,s,p)
        print('held',s,[(m,[q['p5'] for q in cv[s][m]]) for m in MODES],flush=True)
    totals={m:[sum((cv[s][m][j] for s in SITES),Counter()) for j in range(len(GRID))] for m in MODES}
    choice={m:best(totals[m]) for m in MODES}
    x,y=subset(pairs,None)
    p,loss=net.learn(x,y,parity)
    check(src==version() and len(x)==total['phone']+total['research'],'Training data')
    save('model',dict(source=src,format=1,strength=choice,params={k:v.tolist() for k,v in p.items()}))
    q,selected=load()
    np.testing.assert_array_equal(net.forward(q,x)[-1],net.forward(p,x)[-1])
    check(choice==selected,'Strength mismatch')
    print(choice,totals,loss[:1],loss[-1:],flush=True)
    save('training',dict(source=src|stamp('model.json'),sites=counts,total=total,
         dimensions=x.shape[1],weights=sum(m.size for m in p.values()),loss=loss,
         scale=GRID,folds=cv,pooled=totals,strength=choice))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
