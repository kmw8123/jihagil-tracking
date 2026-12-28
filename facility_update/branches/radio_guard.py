"""Age-only input guard. Keep the frozen observation model for parity."""
import numpy as np
from unseen_site import static_map as sm

def receive(events,times):
    # The frozen observer sets changed up to 3 seconds but requires <=2.5
    # to use any key, which can leave an empty candidate list at startup.
    if not len(times):return []
    if not np.all(np.isfinite(times)) or np.any(np.diff(times)<=0):raise ValueError('Clock')
    recent=[]
    i=0
    previous=-float('inf')
    for e in events:
        ts=e[0]
        if not np.isfinite(ts) or ts<previous:raise ValueError('Radio order')
        previous=ts
        while i<len(times) and times[i]<ts:i+=1
        if i>=len(times):break
        if times[i]-ts<=2.5:recent.append(e)
    return sm.observe(recent,times)
