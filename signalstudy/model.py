"""Causal distance-aged RF fingerprints and reliability-weighted kernel regression."""
import math

import numpy as np
from scipy.linalg import solve
from scipy.sparse import csr_matrix, hstack, diags
from scipy.spatial.distance import cdist
from tracking.signals import scans, vectorize


def aged_scans(buf,times,speed):
    """Aggregate RSS dispersion with physical age, using already observed packets."""
    if np.any(np.diff(times)<0):
        raise ValueError("Time must be monotone")
    streams=([],[])
    for line in buf.splitlines():
        if line[:5] not in (b"BLE4;",b"WIFI;"):
            continue
        item=line.split(b";")
        wifi=int(item[0]==b"WIFI")
        try:
            t=float(item[1])
            key=item[3+wifi]
            db=float(item[4+2*wifi])
            if key and np.isfinite(t) and -110<db<-10:
                streams[wifi].append((t,key,db))
        except (ValueError,IndexError):
            pass
    odom=np.r_[0,np.cumsum(.5*np.clip(speed,0,3))]
    def length(t):
        return odom[min(len(odom)-1,max(0,int(t*2)))]
    features=[]
    for events,tau,ttl in zip(streams,(1.35,3.5),(5.,10.)):
        events.sort(key=lambda x:x[0])
        j=0
        live={}
        rows=[]
        for t in times:
            while j<len(events) and events[j][0]<=t:
                when,key,r=events[j]
                metres=length(when)
                if key in live and when-live[key][0]<=ttl:
                    older,x,n,first,second=live[key]
                    factor=math.exp(-(when-older)/tau-(metres-x)/4.)
                    live[key]=(when,metres,1+factor*n,r+factor*first,r*r+factor*second)
                else:
                    live[key]=(when,metres,1.,r,r*r)
                j+=1
            row={}
            expired=[]
            distance=length(t)
            for key,(old,x,n,s,ss) in live.items():
                if t-old>ttl:
                    expired.append(key)
                    continue
                mean=s/n
                var=max(0.,ss/n-mean**2)
                decay=math.exp(-.5*((t-old)/tau+(distance-x)/4.))
                power=max(0.,mean+104.)**1.8
                row[key]=decay*power/math.sqrt(1+var/64)
            for key in expired:
                del live[key]
            rows.append(row)
        features.append(rows)
    return features


def normalized(x):
    mag=np.sqrt(x.multiply(x).sum(1).A1)
    return (diags(1/np.maximum(1e-12,mag))@x).tocsr()


def _projection(x,y):
    # Each source receives lower weight when its power varies widely at one
    # landmark relative to its between-landmark variability. Shrink rare keys.
    count=np.asarray(y.sum(0)).ravel()
    sums=y.T@x
    ss=x.multiply(x).sum(0).A1
    site_ss=(diags(1/count)@sums).multiply(sums).sum(0).A1
    grand_ss=np.square(x.sum(0).A1)/x.shape[0]
    discr=np.clip((site_ss-grand_ss)/np.maximum(1e-8,ss-grand_ss),0,1)
    hits=x.getnnz(axis=0)
    return np.sqrt(.08+discr*hits/(hits+6)).astype(np.float32)


def _lookup(rows):
    return {v:i for i,v in enumerate(sorted({key for r in rows for key in r}))}


def _kernel(similarity):
    return (similarity+similarity**2+similarity**4)/3.


class Fingerprint:
    """Private in-memory fit. Neither location coordinates nor keys are serialized."""
    def __init__(self,training):
        ordinary=[[],[]]
        aged=[[],[]]
        pts=[]
        for radio,t,speed,points in training:
            x=scans(radio,t)
            a=aged_scans(radio,t,speed)
            for k in (0,1):
                ordinary[k].extend(x[k])
                aged[k].extend(a[k])
            pts.append(points)
        targets=np.vstack(pts)
        sites,classes=np.unique(targets,axis=0,return_inverse=True)
        self.sites=sites
        y=np.eye(len(sites),dtype=np.float32)[classes]
        Y=csr_matrix(y)
        words=[_lookup(r) for r in ordinary]
        old=[vectorize(r,v) for r,v in zip(ordinary,words)]
        self.baseline=(words,old,targets)
        self.channels=[]
        weights=[]
        blocks=[]
        for group in aged:
            vocab=_lookup(group)
            base=vectorize(group,vocab)
            importance=_projection(base,Y)
            x=normalized(base.multiply(importance).tocsr())
            # Estimate source-family reliability only on training examples.
            A=(x@x.T).toarray()
            same=classes[:,None]==classes[None,:]
            np.fill_diagonal(same,False)
            valid=(A.diagonal()>0)
            np.fill_diagonal(A,0)
            within=(A*same).sum()/max(1,same.sum())
            outside=(A*(~same)).sum()/max(1,(~same).sum()-len(classes))
            weight=max(.02,within-outside)*valid.mean()
            self.channels.append((vocab,importance))
            blocks.append(x)
            weights.append(float(weight))
        self.weights=np.asarray(weights,dtype=np.float32)
        if not self.weights.sum():
            raise ValueError("Training has no valid signals")
        self.weights/=self.weights.sum()
        self.train=normalized(hstack([x*np.sqrt(w) for x,w in zip(blocks,self.weights)],format="csr"))
        sim=(self.train@self.train.T).toarray()
        gram=_kernel(sim)
        gram.flat[::len(gram)+1]+=.18
        self.coef=solve(gram,y,assume_a="pos")
        self.prototypes=normalized(Y.T@self.train)
        self.distance=cdist(sites*[1,1,7],sites*[1,1,7])
        self.cover=(self.distance<=4.95).astype(np.float32)

    def likelihood(self,radio,times,speed):
        rows=aged_scans(radio,times,speed)
        blocks=[]
        for group,(vocab,importance),w in zip(rows,self.channels,self.weights):
            query=vectorize(group,vocab).multiply(importance).tocsr()
            blocks.append(normalized(query)*np.sqrt(w))
        query=normalized(hstack(blocks,format="csr"))
        gram=(query@self.train.T).toarray()
        kern=_kernel(gram)@self.coef
        proto=(query@self.prototypes.T).toarray()
        quality=gram.max(1)
        return kern,proto,quality

    def decode(self,scores,quality,speed,*,motion=True):
        """One-sided state update. No first fix, GT floor, labels, or chosen route."""
        result=np.full((len(scores),4),np.nan)
        result[:,3]=0.
        previous=None
        path_length=0.
        # Geometric mean of discriminative and prototype likelihoods is used
        # upstream, so scores are unnormalized natural logarithms.
        probs=np.exp(scores-scores.max(1)[:,None])
        for i,row in enumerate(probs):
            path_length+=.5*float(speed[i])
            if quality[i]<1.e-6:
                continue
            if motion and previous is not None:
                # Downweight jumps beyond plausible motion while retaining a
                # nonzero tail, so one bad estimate cannot lock out recovery.
                delta=self.distance[previous]
                row*=.23+.77*np.exp(-.5*(delta/(4.5+path_length))**2)
            row/=row.sum()
            mass=self.cover@row
            centre=(mass+.08*row).argmax()
            keep=self.cover[centre]*row
            keep/=keep.sum()
            result[i,:2]=keep@self.sites[:,:2]
            result[i,2]=self.sites[centre,2]
            result[i,3]=quality[i]*mass[centre]
            if result[i,3]>.07:
                previous=centre
                path_length=0.
        return result

    def localize(self,radio,times,speed,*,limit_jumps=False):
        """One estimate per 0.5 s. Input speed and times must share the zero-based grid."""
        if len(times)!=len(speed) or not np.allclose(times,.5*np.arange(1,len(times)+1)):
            raise ValueError("Use the causal 0.5 s sensor grid")
        kernel,prototype,quality=self.likelihood(radio,times,speed)
        return self.decode(8*kernel+10*prototype,quality,speed,motion=limit_jumps)
