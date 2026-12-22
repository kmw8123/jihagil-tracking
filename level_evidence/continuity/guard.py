"""One forecast per base-floor visit, using current movement polarity and map evidence."""
import numpy as np
from .policy import inputs,Latch


POLICIES=('direction','sustained','last_second','final_tick','once')


class Decision:
    def __init__(self,key):
        if key not in POLICIES:raise ValueError('Unknown policy')
        self.key=key
        self.guard=Latch('anchored' if key in ('last_second','final_tick') else 'transition')
        if key=='final_tick':self.guard.need=1
        self.guard.limit=16
        self.last=None
        self.spent=False
        self.age=0

    def step(self,base,valid,best,score,approach,transition,polarity,count):
        if not valid or self.last!=base:
            self.spent=False
            self.age=0
            self.last=base if valid else None
        else:self.age+=1
        forward=(best==base+polarity) and polarity!=0
        if self.key=='once':vote=transition
        elif self.key=='last_second':vote=approach and count>=24
        elif self.key=='final_tick':vote=approach and count>=25
        else:
            vote=forward and transition and (self.key=='direction' or count>=16)
        vote=vote and self.age>=24 and not self.spent
        shown=self.guard.step(base,valid,best,score,vote)
        if shown!=base:self.spent=True
        return shown


def predict(row):
    _,ok,best,scores,votes=inputs(row)
    out={}
    for k in POLICIES:
        state=Decision(k)
        steps=zip(row['level'],ok,best,scores,votes['anchored'],votes['transition'],
                  row['pending'],row['count'],strict=True)
        out[k]=np.array([state.step(*a) for a in steps])
    return out
