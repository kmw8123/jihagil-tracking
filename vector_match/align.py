"""Online local sequence alignment along surveyed paths, in metre order."""
import numpy as np
from .arc import N


def emission(x, ref, vector):
    # Similarity in [-1,1], with nearly flat patches yielding little
    # positive evidence even on a perfect match.
    a = x[:9]
    b = ref[:,:9]
    noise = np.array([8.,8.,13., 21.,21.,28., 32.,32.,45.],dtype='f')
    ratio = 2.*a*b/(a*a+b*b+noise)
    components = ratio[:,0::3]+ratio[:,1::3]
    if vector:
        components += ratio[:,2::3]
    field = (components[:,0]+components[:,1]+components[:,2]*.85)/(2.85*(2.+vector))
    bearing = x[9]*ref[:,9]+x[10]*ref[:,10]
    curve = x[12]*ref[:,12]+x[13]*ref[:,13]
    shape = abs(x[11]-ref[:,11])
    absolute = (1./(1.+((x[15]-ref[:,15])/10.)**2)
                +.4/(1.+((x[14]-ref[:,14])/24.)**2))
    reward = (field+.145*(bearing-.72)+.10*(curve-1.)-.05*shape
              +.10*(absolute-.85)-.155)
    return reward,field,bearing,absolute


def transition(state, links, reward):
    # Separate blocks never inherit each other's scores. Zero starts a new trace.
    best = state-.39
    one = state[:-1]
    two = state[:-2]-.32
    best[1:] = np.maximum(best[1:],np.where(links[1:]>=1,one,0.))
    best[2:] = np.maximum(best[2:],np.where(links[2:]>=2,two,0.))
    return np.maximum(0.,.956*np.maximum(0.,best)+reward)


class Search:
    def __init__(self, bank, vector=True):
        self.bank=bank
        self.vector=vector
        self.state=np.zeros(len(bank.z),dtype='f')

    def tick(self,x):
        b=self.bank
        r,field,bearing,absolute=emission(x,b.x,self.vector)
        state=transition(self.state,b.same,r)
        self.state=state
        values=state*(.84+.16*b.quality)
        if not np.isfinite(values).all():
            raise ValueError('Invalid field evidence')
        scores=values.copy()
        picks=[]
        for j in range(N):
            i=int(scores.argmax())
            if scores[i] < .14:
                break
            loc=b.z[i]
            dist=abs(b.z-loc)
            mask=dist < 3.6
            scores[mask]=0.
            competitor=scores.max()
            other=values[mask & (b.group!=b.group[i])].max(initial=0.)
            support=(values[mask]**3).sum()/(values**3).sum().clip(.01)
            features=(values[i],values.max(),competitor,values[i]-competitor,
                      values[i]/max(.1,values.max()),other,support,
                      field[i],bearing[i],absolute[i],b.quality[i],
                      abs(x[11]-b.x[i,11]),x[11],abs(x[13]),
                      np.mean(abs(x[:9])),np.mean(abs(b.x[i,:9])),
                      np.mean(abs(x[:9]-b.x[i,:9])),float(j))
            picks.append((loc,features))
        return picks


class Stream:
    def __init__(self,bank,vector=True):
        from .arc import Samples
        self.obs=Samples()
        self.bank=bank
        self.vector=vector
        self.level=None
        self.search=None

    def tick(self,f,height,h,step):
        if f!=self.level or not np.isfinite(height) or abs(h)==0. or not np.isfinite(h):
            self.level=f
            self.search=Search(self.bank[f],self.vector) if f in self.bank else None
        items=self.obs.tick(f,height,h,step)
        if self.search is None or not items:
            return []
        for x,residual in items:
            picks=self.search.tick(x)
        return [(p+residual,feat) for p,feat in picks]
