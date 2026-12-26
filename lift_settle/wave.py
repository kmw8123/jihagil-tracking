"""Evaluate a pulse pair only after three more *observed* quarter-second bins."""
from pathlib import Path
from hashlib import sha256
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from lift_inertial import model
from lift_inertial.signals import require
from lift_causal.fusion import Fusion

HERE=Path(__file__).resolve().parent
LAG=3
DIMS=27+6+7+7+8

def features(x):
    p=model.pairs(x)
    # p.index is the second bin in the braking average, not its centre.
    j=p.index-1
    i=j-np.rint(p.features[:,24]*model.HZ).astype(int)
    start=i-2
    end=j+1+LAG
    nz=np.r_[0,np.cumsum(~np.isfinite(x).all(axis=1))]
    keep=(start>=0)&(end<len(x))&(nz[start.clip(min=0)]==nz[(end+1).clip(max=len(x))])
    if not np.any(keep):
        return model.Hypotheses(np.empty(0,int),np.empty(0,int),np.empty(0),np.empty((0,DIMS)))
    i,j,d=i[keep],j[keep],p.sign[keep]
    a=.65*x[:,0]+.35*x[:,2]
    v=np.r_[0,np.cumsum(np.where(np.isfinite(a),a-model.G,0.))]
    g=(v[j-1]-v[i+3])/(j-i-4)+model.G
    def segment(idx):
        return d[:,None]*(a[idx]-g[:,None])
    onset=segment(i[:,None]+np.arange(-2,5))
    braking=-segment(j[:,None]+np.arange(-2,5))
    center=segment(i[:,None]+np.rint((j-i)[:,None]*np.arange(1,7)/7).astype(int))
    signed=np.maximum(-3,np.minimum(3,np.c_[onset,braking]))
    left,right=np.split(signed,2,axis=1)
    balance=.25*(left.sum(1)-right.sum(1))
    extra=np.c_[np.std(left[:,:2],1),np.std(right[:,-2:],1),
                np.mean(left[:,:2],1),np.mean(right[:,-2:],1),
                np.mean(abs(left-right),1),abs(balance),np.median(abs(center),1),
                np.mean(x[j[:,None]+[2,3,4],3],1)]
    z=np.c_[p.features[keep],center,signed,extra]
    require(z.shape[1]==DIMS and np.isfinite(z).all(),'Unexpected wave features')
    return model.Hypotheses(end[keep],d,p.score[keep],z)

def fit(proposals,y):
    sampled=[v for p,t in zip(proposals,y,strict=True) for v in model.samples(p,t)]
    x,labels,w=[np.asarray(q) for q in zip(*sampled,strict=True)]
    for val in [0,1]:
        w[labels==val]/=sum(w[labels==val])
    clf=ExtraTreesClassifier(n_estimators=160,min_samples_leaf=2,random_state=261226,n_jobs=1)
    clf.fit(x,labels,sample_weight=w*len(labels)/2)
    h=sha256()
    for tree in clf.estimators_:
        for k in ('feature','children_left','children_right','threshold','value'):
            h.update(getattr(tree.tree_,k).tobytes())
    return clf,dict(weights=h.hexdigest(),features=DIMS,rows=len(x),positives=int(sum(labels)))

def events(p,scores,received):
    return [(float(received[i]),int(i),int(d),float(v))
            for i,d,v in zip(p.index,p.sign,scores,strict=True) if v>=.65]

class Confirm(Fusion):
    def __init__(self,t,n):
        super().__init__()
        self.threshold=t
        self.streak=n

    def flush(self):
        if self.pending:
            top=max(self.pending,key=lambda q:q[2])
            run=0
            last=None
            for i,d,s in self.pending:
                if d==top[1] and s>=self.threshold:
                    run=1+run if last==i-1 else 1
                    if run>=self.streak:
                        self.results['wait'].append((self.deadline,top[1]))
                        break
                else:
                    run=0
                last=i
        self.deadline=None
        self.pending=[]

def replay(events,until,config,pressure=(),scenario='missing'):
    batches={}
    for t,v,d in pressure:
        if scenario=='missing':break
        t=float(t)+(2 if scenario=='delayed' else 0)
        if t<=until and (v or d):batches[t]=[(v,d),[]]
    for t,i,d,s in events:
        if t<=until and s>=config[0]:
            batches.setdefault(t,[None,[]])[1].append((i,d,s))
    f=Confirm(*config)
    for t in sorted(batches):
        f.update(t,*batches[t])
    if f.now<until:f.update(until)
    return f.results['wait']

def score(streams,truth):
    sets=[set(d for _,d in e) for e in streams]
    groups=dict(correct=0,opposite=0,omitted=0,false_alarm=0,quiet=0)
    for options,t in zip(sets,truth,strict=True):
        if t:
            key='opposite' if -t in options else 'correct' if t in options else 'omitted'
        else:key='false_alarm' if options else 'quiet'
        groups[key]+=1
    groups['utility']=groups['correct']-4*groups['opposite']-10*groups['false_alarm']
    return groups
