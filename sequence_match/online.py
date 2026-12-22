"""Stateful second-stage tracker. Inputs are already time-synchronized sensor features."""
from collections import deque
import numpy as np
from signal_sequence import history as h,control
from . import samples,align,policy


class Tracker:
    """One half-second update at a time. Neither a route id nor its endpoint is an input."""
    def __init__(self,keys,banks,models,mode='full',strict=False):
        if mode not in ('full','sparse','none'):
            raise ValueError('Unknown receiver')
        self.keys=keys
        self.banks=banks
        self.models=models
        self.mode=mode
        self.strict=strict
        self.history=deque(maxlen=201)
        self.hits=deque(maxlen=101)
        self.count=0
        self.last=None
        self.score=None
        self.level=None
        self.pos=None
        self.left=0
        self.target=0j

    def retrieve(self,q):
        f=q['level'][0]
        bank=self.banks.get(f)
        new=q['reset'][0] or f!=self.level
        self.level=f
        row={k:np.zeros(align.KEEP,'f4') for k in
             ('score','error','wifi','ble','direction','mag','instant','reverse')}
        row['z']=np.zeros(align.KEEP,complex)
        row['fresh']=q['wifi'].any() or q['ble'].any()
        if bank is not None:
            if new or self.score is None:
                self.score=np.zeros(len(bank['step1']),'f4')
            vals=align.fields(q,bank)
            self.score=align.step(self.score,vals[0][0],bank,q['speed'][0])
            i,j=align.choose(self.score,bank)
            cut=slice(0,len(j))
            row['z'][cut]=bank['z'][i]
            row['score'][cut]=self.score[j]
            row['error'][cut]=bank['err'][j]
            row['reverse'][cut]=i!=j
            for key,a in zip(('instant','wifi','ble','direction','mag'),vals,strict=True):
                row[key][cut]=a[0,j]
        else:
            self.score=None
        return row

    def decide(self):
        r=list(self.history)
        t=np.array([x[0] for x in r])
        v=np.array([x[1] for x in r])
        s=np.array([x[2] for x in r])
        # Only the last four displacements, last two magnetic records and new packets are needed.
        z=r[-5:]
        w=dict(t=t[-5:],mag=np.stack([x[3] for x in z]),valid=np.array([x[4] for x in z]))
        for k in (*h.PACKET,'selected'):
            w[k]=np.concatenate([x[5][k] for x in z[-2:]])
        seq=samples.sequence(w,v[-5:],s[-5:,2],self.keys,self.mode)
        entry=self.retrieve(h.pick(seq,slice(-1,None)))
        self.hits.append(entry)
        hits={k:np.stack([hit[k] for hit in self.hits]) for k in entry}
        hits['ticks']=np.arange(0,len(r),2)
        x,ok=policy.features.frame(s,v,hits)
        valid=ok[-1]
        if not valid.any():
            return None
        f=x[-1,valid]
        value=self.models['benefit'].predict(f).clip(-2.,1.).astype('f4')
        quality=self.models['quality'].predict(f).clip(0.,1.).astype('f4')
        j=np.argmax(value)
        goal=entry['z'][valid][j]
        radius=abs(goal-complex(*s[-1,:2]))
        min_gain,min_quality=(.4,.6) if self.strict else (.18,.42)
        if 1.<=radius<=20. and value[j]>=min_gain and quality[j]>=min_quality:
            return goal
        return None

    def push(self,t,velocity,screen,magnetic,valid,packets):
        if (not np.isfinite(t) or self.last is not None and abs(t-self.last-.5)>1.e-6
              or not np.isfinite(velocity) or np.shape(screen)!=(3,) or not np.isfinite(screen).all()
              or np.shape(magnetic)!=(3,)):
            raise ValueError('Invalid half-second state')
        if len({len(packets[k]) for k in (*h.PACKET,'selected')})!=1:
            raise ValueError('Packet length')
        if not np.all((packets['time']>t-.5)&(packets['time']<=t)):
            raise ValueError('Callback outside its arrival bin')
        switch=self.last is None or self.history[-1][2][2]!=screen[2]
        self.history.append((t,velocity,np.array(screen),np.array(magnetic),bool(valid),
            {k:np.array(packets[k],copy=True) for k in (*h.PACKET,'selected')}))
        self.last=t
        new=self.decide() if self.count%2==0 else None
        self.count+=1
        base=complex(*screen[:2])
        if switch:
            self.left=0
        elif new is not None:
            self.left=4
            self.target=new
        elif self.left:
            self.target+=velocity
        dest=base
        if self.left:
            dest+=control.cap(self.target-base,12.)*.8*min(1.,self.left/2.)
            self.left-=1
        self.pos=base if self.pos is None else self.pos+control.cap(dest-self.pos,1.5)
        return np.array([self.pos.real,self.pos.imag,screen[2]])
