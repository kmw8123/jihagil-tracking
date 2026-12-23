"""Training only. Every label is the last half-second screen before a real fix."""
from collections import Counter
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from history_rank import survey as sv
from . import SITES,stamp,save,check
from .coast import WIDTH,design,weights,offset


def version():
    return stamp('__init__.py COAST.md fit.py coast.py ../history_rank/survey.py ../history_rank/survey.json '
                 '../signal_sequence/prepare.py')


def examples(w,h):
    np.testing.assert_array_equal(w['v'],h['v'])
    np.testing.assert_array_equal(w['t'],h['t'])
    y=w['mark'][1:]
    j=w['t'].searchsorted(y[:,0],side='right')-1
    check((j>=0).all() and (np.diff(j)>0).all() and (y[:,0]-w['t'][j]<=.501).all(),'Clock mismatch')
    view=h['phone_view']
    v=h['v']
    x,a,age=design(view,v,np.zeros(len(v),bool))
    valid=(view[j,2]==y[:,3])&(age[j]>=4)
    error=w['z'][1:]-(view[j,0]+1j*view[j,1])
    return (x[j][valid],a[j][valid],error[valid]),Counter(walks=1,marks=len(j),used=int(valid.sum()))


def merge(data):
    return tuple(np.concatenate(v) for v in zip(*data,strict=True))


def objective(theta,x,a,y):
    b=theta.reshape(WIDTH,3)
    p=weights(x,b)
    shift=(p*a).sum(1)
    residual=shift-y
    d=np.sqrt(.09+abs(residual)**2)
    cost=.18*d
    slope=np.full(len(x),.18)
    for edge,w in ((3.,.4),(5.,1.)):
        s=expit((d-edge)/.75)
        cost+=w*s
        slope+=w*s*(1.-s)/.75
    g=(residual.conj()[:,None]*(a-shift[:,None])).real*p*(slope/d)[:,None]
    reg=.001
    return cost.mean()+.5*reg*(theta@theta),(x.T@g[:,1:]/len(x)).ravel()+reg*theta


def train(data):
    opt=minimize(objective,np.zeros(WIDTH*3),args=data,method='L-BFGS-B',jac=True,
                 options={'maxiter':180,'gtol':1.e-7})
    check(opt.success and np.isfinite(opt.x).all(),'Optimization failed')
    return opt.x.reshape(WIDTH,3),dict(loss=round(float(opt.fun),8),steps=int(opt.nit))


def grade(err):
    return dict(n=len(err),p3=int((abs(err)<=3.).sum()),p5=int((abs(err)<=5.).sum()))


def main():
    src=version()
    meta=sv.ready()
    files=sv.rt.p.ready()
    counts={}
    pool={}
    for s in SITES:
        rows=sv.rt.p.train(s,files)
        data=[]
        c=Counter()
        for i,w in enumerate(rows):
            row,n=examples(w,sv.load(s,i,meta['files']))
            data.append(row)
            c.update(n)
        counts[s]=c
        pool[s]=merge(data)
        print(s,c,flush=True)
    folds={}
    for s,(x,a,y) in pool.items():
        beta,log=train(merge([pool[k] for k in SITES if k!=s]))
        folds[s]=dict(before=grade(y),after=grade(y-offset(x,a,beta)),**log)
    beta,log=train(merge(pool.values()))
    total=sum(counts.values(),Counter())
    check((total['walks'],total['marks'])==(311,4032) and src==version()
          and meta==sv.ready() and files==sv.rt.p.ready(),'Bad training inputs')
    save('mixture',dict(source=src,total=total,sites=counts,folds=folds,beta=beta.tolist(),**log))
    print(log,folds)


if __name__=='__main__':
    main()
