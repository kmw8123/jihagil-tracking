"""Independent checks of how local drift changes interact with fixes."""
from ..anchor_guard.stream import Branch,Pair
from ..motion_uncertainty.learn import multiplier,np
class Local(Branch):
    def __init__(self,start,mode):
        super().__init__(start)
        self.mode=mode
        self.cost=0.
        self.base=None
    def advance(self,c,full,guard,omit):
        k=self.adjusted
        if self.mode=='fixed':k=self.base
        elif self.mode=='integrated':
            self.cost+=abs(c[1])*k
            k=self.cost/(self.since+abs(c[1])) if self.since+abs(c[1])>0 else self.base
        accepted,blocked=super().advance((*c[:4],k,*c[5:]),full,guard,omit)
        if accepted:self.cost=0.
        return accepted,blocked

ARMS=('fixed','adaptive','fusion','reading','integrated')
def check_arm(start,context,fitted):
    vec=np.asarray([r[1] for r in context])
    scale=multiplier(vec,fitted)
    out={}
    for arm in ARMS:
        state=Pair(start,True)
        mode='fixed' if arm in ('fixed','fusion') else 'integrated' if arm=='integrated' else 'adaptive'
        state.free=Local(start,mode)
        state.full=Local(start,mode)
        values=[];audit=[];p=0.
        for c,v in zip(context,scale,strict=True):
            state.free.base=state.full.base=c[4]
            k=c[4]*float(v)
            state.free.adjusted=state.full.adjusted=k
            if arm=='integrated':
                p+=k*abs(c[1])
                length=state.length+abs(c[1])
                if length>0:k=p/length
            elif arm in ('fixed','reading'):k=c[4]
            value,taken,blocked=state.advance((*c[:4],k,*c[5:]))
            if arm=='integrated' and state.length==0:p=0.
            audit.append((taken,blocked))
            values.append(value)
        out[arm]=np.asarray(values),audit,[]
    return out
