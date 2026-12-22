"""Identify distinct radio reception intervals, separately from reusing old scores."""
import numpy as np
from . import history as h


def packets(w,keys,m):
    if m not in ('fast','full','sparse','none'):
        raise ValueError('Unknown mask')
    t=w['t']
    use=(w['age']<=5.)&(w['db']>-104.)
    if m=='sparse':
        use&=w['selected']
    if m=='none':
        use[:]=False
    rows=t.searchsorted(w['time'])
    use&=(rows<len(t))&(w['time']>t[0]-.5)
    columns=[]
    for k,ids in enumerate(keys):
        keep=use&(w['kind']==k)&np.isin(w['source'],ids)
        # Count half-second intervals, not transmitters or repeated callback rows.
        columns.append(np.bincount(rows[keep],minlength=len(t))>0)
    return np.column_stack(columns)


def count(events,f,width):
    if events.shape!=(len(f),2) or events.dtype!=bool or width<1:
        raise ValueError('Bad observation mask')
    i=np.arange(len(f))
    start=np.maximum.accumulate(np.where(np.r_[True,f[1:]!=f[:-1]],i,0))
    r=np.cumsum(np.vstack([np.zeros((1,3),int),np.c_[events,events.any(1)]]),axis=0)
    return r[i+1]-r[np.maximum(i+1-width,start)]
