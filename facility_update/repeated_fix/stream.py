"""Allow a second consistent GPS sample prospectively; never write old states."""
from ..anchor_guard.stream import Branch,Pair,np


def consistent(pending,stamp,measurement,slope):
    when,carried,first_width,distance=pending
    z,width=measurement
    return (3.<=stamp-when<=12. and
            abs(carried-z)<=np.hypot(np.hypot(first_width,slope*distance),width))


class Second(Branch):
    def __init__(self,start):
        super().__init__(start)
        self.pending=None
        self.stamp=None
        self.status='none'
        self.suppress=False

    def advance(self,c,full,guard,omit):
        tm,step,fl,levels,slope,gps,radio,stairs,baro=c
        if fl in levels and self.level!=fl:self.pending=None
        if self.pending is not None:
            when,carried,width,distance=self.pending
            self.pending=(when,carried+step,width,distance+abs(step))
        # Preserve the state before this tick. Branch.advance does not read pending.
        prior=self.clone() if gps is not None and self.pending is not None else None
        used,blocked=super().advance(c,full,guard,omit)
        if used=='gps':
            self.pending=None
        elif 'gps' in blocked:
            stamp=self.stamp
            if stamp is None or not tm-.5000001<=stamp<=tm:raise ValueError('GPS timestamp')
            if self.pending is None:
                self.status='first'
            elif stamp-self.pending[0]<3.:
                self.status='early'
                return used,blocked
            elif not self.suppress and consistent(self.pending,stamp,gps,slope):
                # In the original ordering any prior proposals were already rejected.
                # Replay this tick with only GPS eligible on the GNSS-enabled branch.
                # The other branch keeps its normal measurements and protection.
                retry=(*c[:6],None,None,baro)
                accepted,_=Branch.advance(prior,retry,full,False,omit)
                if accepted!='gps':raise AssertionError('Original quality gate bypassed')
                self.__dict__.update(prior.__dict__)
                self.pending=None
                self.status='released'
                return 'gps',blocked[:blocked.index('gps')]
            else:
                self.status='expired' if stamp-self.pending[0]>12. else 'different'
            self.pending=(stamp,gps[0],gps[1],0.)
        return used,blocked


def one(pair,c,stamp,suppress=False):
    b=pair.full
    b.stamp=stamp
    b.status='none'
    b.suppress=suppress
    if not np.isfinite(c[2]):b.pending=None
    row,_,_=pair.advance(c)
    return row,b.status


def predict(start,context,packet):
    pair=Pair(start,True)
    pair.full=Second(start)
    ids,stamps=packet[0][:2]
    clock=dict(zip(ids,stamps,strict=True))
    path=[];log=[];trials=[]
    for i,c in enumerate(context):
        prior=pair.clone() if c[5] is not None else None
        row,status=one(pair,c,clock.get(i))
        path.append(row)
        log.append(status)
        if status=='released':
            window=[one(prior,q,clock.get(i+j),suppress=j==0)[0]
                    for j,q in enumerate(context[i:i+21])]
            trials.append((i,'release',np.array(window)))
    return np.asarray(path),log,trials
