"""Constrain slow barometric drift by physical units and local stability."""
import numpy as np
from collections import deque

def guarded(obs,geo,level,*,rate=.025):
    levels=geo['levels']
    elevation=geo.get('heights',levels*geo['height'])
    idx=int(np.argmin(abs(levels-level)))
    p=obs['p']
    z=elevation[idx]-8434.5*np.log(p/p[0])
    window=deque([z[0]],maxlen=21)
    result=[]
    offset=0.
    current=z[0]
    for reading in z[1:]:
        if not np.isfinite(reading):
            result.append([current,levels[idx]])
            window.clear()
            continue
        window.append(reading)
        current=reading-offset
        near=int(np.argmin(abs(elevation-current)))
        if abs(elevation[idx]-current)>abs(elevation[near]-current)+.34:idx=near
        # A passing half landing or moving staircase must not be fitted as weather.
        if len(window)==window.maxlen and max(window)-min(window)<1.2:
            d=sum(window)/len(window)-offset-elevation[idx]
            if abs(d)<1.35:offset+=min(.5*rate,max(-.5*rate,.035*d))
        result.append([current,levels[idx]])
    return np.array(result)
