"""Evidence from every floor, with a causal, speed-limited correction."""
import numpy as np
from signal_sequence import history as h
from aihub71420.glide import cap

POLICIES=('joint','floor','wifi')
DECAY=(1.,.66,.38)


def received(w,keys,mode):
    """Count distinct Wi-Fi update ticks, not APs or repeated votes on stale scans."""
    t=w['t']
    if mode not in ('full','sparse','none'):
        raise ValueError('Unknown mask')
    keep=(w['kind']==0)&(w['age']<=5.)&(w['db']>-104)&np.isin(w['source'],keys[0])
    if mode=='sparse':
        keep&=w['selected']
    if mode=='none':
        keep[:]=False
    obs=w['time'][keep]
    slots=t.searchsorted(obs[obs>t[0]-.5])
    on=np.zeros(len(t),bool)
    on[slots[slots<len(t)]]=True
    n=np.r_[0,np.cumsum(on)]
    idx=np.arange(len(t))+1
    return n[idx]-n[(idx-20).clip(0)]


def choose(scores,bank):
    """Reject ambiguous best floors even when the first row happens to win."""
    k=scores.argmax(1)
    row=np.arange(len(k))
    floor=bank['floor'][k]
    second=np.where(bank['floor'][None,:]!=floor[:,None],scores,-np.inf).max(1)
    definite=np.isfinite(second)&(scores[row,k]>second+1.e-4)
    return floor,bank['z'][k],definite


def votes(x,bank,screen):
    score=sum(a*(x['wifi_unit'][:,i]@bank['wifi_unit'][:,i].T)
              for i,a in enumerate(DECAY))
    # Suppress insignificant BLAS precision differences at equal similarities.
    score=np.round(score.astype(float),5)
    d=abs(screen[:,None]-bank['z'])
    plain,z,ok=choose(score,bank)
    local,p,near=choose(score-np.minimum(d,20.)/45.,bank)
    mixed,_,sure=choose(h.rank(x,bank),bank)
    consensus=ok&near&sure&(plain==local)&(plain==mixed)
    return dict(f=plain,z=z,target=p,radio=ok,agree=consensus)


def propose(w,v,s,mode,keys,bank):
    """Keep the movement window intact across potentially incorrect floor changes."""
    if (s.ndim!=2 or s.shape[1]!=3 or not np.isfinite(s).all()
            or len(w['t'])!=len(s) or not len(s) or v.shape!=(len(s),)
            or not np.isfinite(v).all()):
        raise ValueError('Invalid display or steps')
    if np.unique(bank['floor']).size<2:
        raise ValueError('At least two surveyed levels required')
    count=received(w,keys,mode)
    x=h.encode(w,v,np.zeros(len(v)),np.arange(len(v)),keys,mode)
    points=s[:,0]+1j*s[:,1]
    parts=[]
    for k in range(0,len(s),128):
        section=slice(k,k+128)
        parts.append(votes(h.pick(x,section),bank,points[section]))
    out={k:np.concatenate([a[k] for a in parts]) for k in parts[0]}
    # A single callback may appear repeatedly in overlapping time windows.
    return dict(out,live=(count>=2)&(x['wifi_unit'][:,0]>0.).any(1))


class Controller:
    def __init__(self,policy):
        if policy not in POLICIES:
            raise ValueError('Unknown policy')
        self.policy=policy
        self.pos=self.floor=None
        self.reset()

    def reset(self):
        self.active=self.pending=None
        self.age=self.run=0
        self.target=0j

    def step(self,row,v,live,f,z,radio,agree,target):
        old=row[2]
        point=complex(*row[:2])
        if not np.isfinite(point) or not np.isfinite(old) or not np.isfinite(v):
            raise ValueError('Missing input')
        if self.pos is None:
            self.pos=point
        if old!=self.floor:
            self.reset()
        self.floor=old
        trusting=radio if self.policy=='wifi' else agree
        dest=z if self.policy=='wifi' else target
        valid=live and trusting and abs(f-old)==1 and np.isfinite(dest)
        if valid:
            self.run=self.run+1 if self.pending==f else 1
            self.pending=f
        else:
            self.run=0
            self.pending=None
        start=False
        if self.run>=3:
            start=(self.active!=f)
            self.active=f
            self.age=0
            self.target=dest
        elif self.active is not None:
            self.age+=1
            self.target+=v
            if self.age>8:
                self.active=None
        active=self.active is not None
        shown=self.active if active else old
        desired=point
        if active and self.policy!='floor':
            # Do not teleport to a different point at a floor change.
            desired+=cap(self.target-point,12.)
        self.pos+=cap(desired-self.pos,1.5)
        return (self.pos.real,self.pos.imag,shown),start,active


def render(s,v,a,policy):
    ctrl=Controller(policy)
    records=[ctrl.step(*r) for r in zip(s,v,*(a[k] for k in
                 ('live','f','z','radio','agree','target')),strict=True)]
    view,starts,on=(np.asarray(col) for col in zip(*records))
    if not np.isfinite(view).all() or (np.linalg.norm(np.diff(view[:,:2],axis=0),axis=1)>1.50001).any():
        raise ValueError('Display speed')
    return view,dict(starts=int(starts.sum()),active=int(on.sum()))


def replay(s,v,w,mode,keys,bank,pressure):
    views={'baseline':s}
    actions={}
    enabled=not pressure and bank is not None and np.unique(bank['floor']).size>=2
    if enabled:
        a=propose(w,v,s,mode,keys,bank)
    for policy in POLICIES:
        if enabled:
            views[policy],actions[policy]=render(s,v,a,policy)
        else:
            views[policy]=s.copy()
            actions[policy]=dict(starts=0,active=0)
    return views,actions
