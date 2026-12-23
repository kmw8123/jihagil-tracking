"""Causal posterior over observed building floors with sparse radio observations."""
import numpy as np
from .controller import Storey


def transition(rows,levels):
    levels=np.unique(np.asarray(levels,float))
    if not len(rows) or not len(levels) or not np.isfinite(levels).all():
        raise ValueError('Invalid survey')
    n=len(levels)
    counts=np.full((n,n),.25)
    counts+=np.eye(n)*60.
    evidence=0
    for row in rows:
        y=row['mark']
        if len(y)<2 or not np.isin(y[:,3],levels).all():
            raise ValueError('Survey outside known floors')
        dt=2.*np.diff(y[:,0])
        if not np.isfinite(dt).all() or np.any(dt<=0):
            raise ValueError('Invalid time interval')
        j=levels.searchsorted(y[:,3])
        for a,b,span in zip(j[:-1],j[1:],dt,strict=True):
            length=max(1.,span)
            if a!=b:
                evidence+=1
                counts[a,b]+=1.
                length-=1.
            counts[a,a]+=.5*length
            counts[b,b]+=.5*length
    return counts/counts.sum(1,keepdims=True),evidence


class Posterior(Storey):
    def __init__(self,levels,start,matrix):
        super().__init__(levels,start)
        n=len(self.levels)
        if (matrix.shape!=(n,n) or not np.isfinite(matrix).all() or np.any(matrix<0.)
                or not np.allclose(matrix.sum(1),1.,atol=1.e-7,rtol=0.)):
            raise ValueError('Invalid transition probabilities')
        self.p=np.eye(n)[self.chosen]
        self.matrix=matrix.copy()
        self.idx=np.arange(n)

    def update(self,prior,mag=None,radio=None):
        current=int(self.levels.searchsorted(prior))
        if current>=len(self.levels) or self.levels[current]!=prior:
            raise ValueError('Invalid motion estimate')
        m,r=self.vector(mag),self.vector(radio)
        self.tick+=1
        if self.tick==0:
            self.prior=current
            return self.levels[self.chosen]
        q=self.p@self.matrix
        n=len(q)
        shift=current-self.prior
        self.prior=current
        if shift:
            duplicate=self.tick-self.corrected<=24 and self.increment*shift>0
            if not duplicate:
                moved=np.bincount((self.idx+shift).clip(0,n-1),weights=q,minlength=n)
                q=.15*q+.85*moved
                self.last=self.tick
            self.increment=0
        if r is not None:
            q*=(.95*r+.05/n)**.8
        if m is not None and self.tick%8==0:
            q*=(.8*m+.2/n)**.2
        q/=q.sum()
        self.p=q
        best=int(q.argmax())
        observed=shift or r is not None or (m is not None and self.tick%8==0)
        if observed and best!=self.chosen and q[best]>=.8 and q[best]>=5*q[self.chosen]:
            if self.tick-self.last>=6:
                self.increment=best-self.chosen
                self.corrected=self.tick
            self.chosen=best
        return self.levels[self.chosen]
