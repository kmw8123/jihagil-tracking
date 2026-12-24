"""Decide levels only. Screen coverage and XY remain fixed."""
from collections import deque
import numpy as np
from altitude_transfer.pressure import require
from level_online import model as online

ARMS = ('inertial','arrival','hybrid','response','cautious')


def proposals(b,start,levels,new,old,x,live):
    require(b.shape==(len(live),3) and new.shape==old.shape==(len(b),len(levels)) and
            np.isfinite(new).all() and np.isfinite(old).all() and start in levels,'Bad score')
    primary = .75*new+.25*online.lag(new,1)
    mix = .70*primary+.30*(.75*old+.25*online.lag(old,1))
    pressure = x[:,0,16]>.5
    slope = x[:,0,25]
    height_error = x[:,:,17]+np.clip(.5*slope[:,None],-.85,.85)
    nearest = abs(height_error).argmin(1)
    fallback = b[:,2].copy()
    level = fallback.copy()
    unknown = ~np.isfinite(level)
    def pick(p,minscore,margin):
        best = p.argmax(1)
        lead = p.max(1)-np.partition(p,-2,axis=1)[:,-2]
        ok = live & (p.max(1)>=minscore) & (lead>=margin)
        return np.where(ok,levels[best],fallback),ok
    single,accepted = pick(primary,.65,.20)
    hybrid,keep = pick(mix,.62,.16)
    # On missing XY, expose a separate level only with current sensor support.
    level[unknown&keep] = hybrid[unknown&keep]
    return dict(arrival=single,hybrid=hybrid,accepted=accepted,keep=keep,
                auxiliary=level,mix=mix,pressure=pressure,near=levels[nearest],
                error=height_error,slope=slope)


def control(b,start,levels,p,links,cautious=False):
    pairs = {}
    for a,d,x,y in links:
        pairs.setdefault((a,d),[]).extend((x,y))
    pairs = {k:np.unique(v) for k,v in pairs.items()}
    out = b[:,2].copy()
    shown = start
    previous = deque(maxlen=20)
    pending = None
    count = 0
    for i,q in enumerate(b):
        want = p['hybrid'][i]
        if not np.isfinite(want):
            pending,count = None,0
            if not np.isfinite(q).all():
                previous.clear()
            continue
        if i==0:
            shown = q[2] if np.isfinite(q[2]) else start
        elif want==shown:
            pending,count = None,0
        else:
            count = count+1 if pending==want else 1
            pending = want
            j = np.searchsorted(levels,want)
            k = np.searchsorted(levels,shown)
            require(j<len(levels) and k<len(levels) and levels[j]==want and levels[k]==shown,
                    'Outside mapped levels')
            xy = complex(*q[:2])
            z = pairs.get((shown,want))
            nearby = z is not None and np.isfinite(xy) and abs(z-xy).min()<=8.
            back = want in previous
            confident = p['keep'][i] and p['mix'][i,j]>=.77 and p['mix'][i,j]-p['mix'][i,k]>=.33
            agreed = p['keep'][i] and q[2]==want
            aligned = (p['pressure'][i] and p['near'][i]==want and
                       abs(p['error'][i,j])+0.5<abs(p['error'][i,k]) and
                       (want-shown)*p['slope'][i]>.4)
            if aligned and (confident or agreed):
                need = 1
            elif nearby and confident and not back:
                need = 1
            elif nearby or confident or agreed:
                need = 2
            else:
                need = 4
            if back and not aligned:
                need = max(need,4)
            if cautious and not (aligned and agreed):
                need = max(need,3 if not back else 6)
            if count>=need:
                shown = want
                pending,count = None,0
        if np.isfinite(q).all():
            out[i] = shown
            previous.append(shown)
        else:
            previous.clear()
    return out


def run(b,start,book,x,live,weights):
    levels = book['profile'][0]
    if len(levels)==1:
        return {k:b.copy() for k in ARMS},np.full(len(b),levels[0]),np.empty((len(b),0))
    raw = online.predict(x,weights['arrival'])
    old = online.predict(x[:,:,:76],weights['online'])
    p = proposals(b,start,levels,raw,old,x,live)
    out = {'inertial':b.copy()}
    for name in ARMS[1:]:
        r = b.copy()
        chosen = p[name] if name in p else control(b,start,levels,p,book['links'],name=='cautious')
        ok = np.isfinite(b).all(1)
        r[ok,2] = chosen[ok]
        r[0] = b[0]
        out[name] = r
    return out,p['auxiliary'],np.column_stack((raw,old,p['mix']))
