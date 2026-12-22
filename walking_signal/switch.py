"""One live history shared by the radio and magnetic-only location models."""
import numpy as np
from .stream import Walker,Grid


class ModalGrid:
    def __init__(self,wireless,field):
        self.full=wireless
        self.mag=Grid(field)
        self.width=self.full.width
        self.pts=np.vstack([self.full.pts,self.mag.pts])
        self.cut=self.mag.width-12
        self.current=(self.width-self.mag.width)//2
        if self.cut<=0 or self.current<=0 or self.current*2!=self.width-self.mag.width:
            raise ValueError('Signal columns do not match')
        self.with_radio=False

    def probability(self,x,ok):
        if x.shape!=(self.width,) or not np.isfinite(x).all():raise ValueError('Bad signal row')
        self.with_radio=bool(ok and (x[self.cut:self.cut+self.current]>0).any())
        if self.with_radio:
            return np.r_[self.full.probability(x,True),np.zeros(len(self.mag.pts))]
        return np.r_[np.zeros(len(self.full.pts)),self.mag.probability(np.r_[x[:self.cut],x[-12:]],ok)]


def streaming(*,t0,ref,wireless,field):
    client=Walker(t0=t0,ref=ref,model=wireless)
    client.grid=ModalGrid(client.grid,field)
    return client
