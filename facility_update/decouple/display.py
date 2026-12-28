"""Output-only, one-way floor overlay. No reference labels or coordinates required."""
import numpy as np
from ..pressure_lead.candidate import trajectory


def overlay(committed,baro,strict,pressure,height,levels):
    """The committed path and confirmed floor are never mutated by claims."""
    n=len(committed)
    if len(pressure)!=n+1 or len(baro)!=n or len(strict)!=n:
        raise ValueError('Mismatched clocks')
    split=committed.copy()
    guarded=committed.copy()
    p=pressure[1:]
    level,ref=trajectory(pressure,height)
    move=strict-baro
    base=committed[:,2]
    for i in range(n):
        if not (np.isfinite(committed[i]).all() and np.isfinite(p[i]) and
                p[i]>0 and base[i]==baro[i] and abs(move[i])==1 and strict[i] in levels
                and base[i] in levels):continue
        split[i,2]=strict[i]
        if i<4 or not np.isfinite(p[i-4:i+1]).all() or np.any(level[i-4:i]!=level[i]):continue
        residual=-8434.5*np.log(p[i]/ref[i])*move[i]
        trend=-8434.5*np.log(p[i]/p[i-4])*move[i]
        if residual>.25*height and trend>=.10*height:guarded[i,2]=strict[i]
    return {'split':split,'guarded':guarded}
