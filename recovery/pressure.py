"""Causal pressure drift correction. Separate post-release experiment on previously seen traces."""
from collections import deque
import numpy as np

def vertical_track(obs,geo,level):
    heights=geo.get('heights',geo['levels']*geo['height'])
    levels=geo['levels']
    active=int(np.argmin(abs(levels-level)))
    p=obs['p']
    if not np.isfinite(p[0]):raise ValueError("No initial barometer reading")
    h=heights[active]-8434.5*np.log(p/p[0])
    # Correct the offset around a stable landing. Freeze while a vertical excursion persists.
    history=deque([h[0]],maxlen=13)
    offset=0.
    seq=[]; still=0; last=h[0]
    for u in h[1:]:
        if not np.isfinite(u):
            seq.append((last,levels[active]));continue
        history.append(u)
        trend=np.mean(list(history)[-3:])-np.mean(list(history)[:3])
        spread=max(history)-min(history)
        if abs(trend)>.55 or spread>1.05:still=0
        else:still+=1
        z=u-offset
        ix=np.argmin(abs(heights-z))
        if abs(heights[active]-z)>abs(heights[ix]-z)+.36:active=ix
        if still>=4:
            offset+=np.clip((z-heights[active])*.055,-.035,.035)
        last=z
        seq.append((z,levels[active]))
    return np.asarray(seq)
