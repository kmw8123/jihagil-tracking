"""Short-horizon, movement-confirmed changes. No use of reference times or future steps."""
import numpy as np
from floors.model import smooth


POLICIES=('project','strong','arrival')


def advance(row,policy):
    if policy not in POLICIES:raise ValueError('Unknown policy')
    level=row['level']
    n=len(level)
    valid=row['valid']&np.isfinite(level)
    mass=row['mass']
    if mass.shape!=(n,3) or (mass<0).any() or not np.isfinite(mass).all():
        raise ValueError('Three finite signal masses required')
    rise=row['pending']
    old=np.where(valid,level,0).astype(int)
    new=(old+rise).clip(0,2)
    i=np.arange(n)
    now=smooth(mass,8)
    past=smooth(mass,32)
    gap=now[i,new]-now[i,old]
    delta=gap-(past[i,new]-past[i,old])
    src=row['motion']
    signal=(src>=.55)&valid[:,None]
    last=smooth(signal,4)*np.minimum(i+1,4)[:,None]
    current=signal[i,1+rise]
    projected=row['count']+last[i,1+rise]
    go=current&(projected>=26)&(gap>=-.40)
    if policy=='strong':
        go&=smooth(row['prob'],4)[i,1+rise]>=.55
    if policy=='arrival':
        go|=(gap>=.15)&(delta>=.25)&(now[i,new]>=.40)&(row['count']>=16)
    go&=valid&(rise!=0)&(row['early']==level+rise)
    return latch(level,valid,row['early'],go,now)


def latch(level,valid,early,go,mass):
    out=level.copy()
    active=None
    conflict=0
    spent=False
    for i,base in enumerate(level):
        if not i or not valid[i] or level[i-1]!=base:
            active=None
            conflict=0
            spent=False
            continue
        if active is None and go[i] and not spent:
            active=int(early[i])
            start=i
            spent=True
        if active is not None:
            old=mass[i,int(base)]
            opposite=old-mass[i,active]>.45
            conflict=conflict+1 if opposite else 0
            if i-start>=16 or conflict>=4:
                active=None
                continue
            out[i]=active
        elif early[i]==base and (i==0 or early[i-1]==base):
            spent=False
    return out


def debounce(level):
    """Require two consecutive observations to replace the previous displayed level."""
    out=level.copy()
    for i in range(1,len(level)):
        if np.isfinite(level[i-1]) and np.isfinite(level[i]) and level[i-1]!=level[i]:
            out[i]=out[i-1]
    return out
