"""Load a single simulated replay. This module is offline and can see labels."""
import threading
import hashlib
from functools import lru_cache
from pathlib import Path
import numpy as np

from .stations import ROOT, load_graph, walks, stations
from .simulate import sensors, donors, stream, complex2, footsteps, checksum
from .grade import Grader

_LOCK = threading.Lock()


@lru_cache(maxsize=3)
def records(site):
    return tuple(walks(site))


def routes(site):
    return [dict(id=r['id'], n=len(r['t']), repeats=4) for r in records(site)]


@lru_cache(maxsize=6)
def predictions(site, run=None):
    if site not in stations:
        raise ValueError("Unknown station")
    path = ROOT/site/'oracle.npz' if run is None else Path(run)/f'{site}.npz'
    with np.load(path, allow_pickle=False) as f:
        keys = f['keys']
        offset = np.r_[0,np.cumsum(keys[:,3].astype(int))]
        ids = f['estimate']
        if len(ids) != offset[-1]:
            raise ValueError("Invalid prediction length")
        before = f['base'] if 'base' in f else None
        return (keys, offset, before, ids)


def packet(r, rep, *, split='test', scenario='mixed'):
    raw, pressure, _ = sensors(r, donors(split), rep)
    o = stream(r['t'], complex2(r['xy']), r['id'], rep, scenario)
    # The inference interface is deliberately smaller than the simulator's input.
    return r['t'].copy(), raw, o, pressure, float(r['floor'][0]), footsteps(r,rep)


def fingerprint(r,repeat,obs):
    t,raw,fixes,pressure,start,steps=obs
    h=hashlib.sha256()
    for item in [start,steps]:
        h.update(np.asarray(item,dtype='<f8').tobytes())
    # Portable fallback for last-bit libm differences on other processors.
    low=h.copy()
    for a in [t,raw.real,raw.imag,pressure,fixes['index'],fixes['z'].real,fixes['z'].imag,fixes['acc']]:
        low.update(np.rint(a*10000.).astype('<i8').tobytes())
    return (r['id'],str(repeat),checksum(t,raw,pressure,fixes),str(len(t)),h.hexdigest(),low.hexdigest())


def check_key(keys, j, r, repeat, obs):
    row=tuple(keys[j])
    key=fingerprint(r,repeat,obs)
    if (row[:2]!=key[:2] or row[3:5]!=key[3:5] or
            (row[2]!=key[2] and row[5]!=key[5])):
        raise ValueError(f"Input differs from the frozen simulation at row {j}")
    return row


@lru_cache(maxsize=3)
def grader(site):
    return Grader(site, graph=load_graph(site))


def values(a):
    a=np.asarray(a)
    if a.dtype.kind == 'b':
        return a.tolist()
    return np.where(np.isfinite(a),a.astype(object),None).tolist()


def points(z):
    return values(np.c_[z.real,z.imag])


def scene(site, route_index, repeat, run=None):
    """Reference, live outputs and diagnostics in metres. Never used by a predictor."""
    if not 0 <= route_index < len(records(site)) or not 0 <= repeat < 4:
        raise ValueError("Invalid route or repeat")
    r=records(site)[route_index]
    t, raw, fixes, p, floor, steps=obs=packet(r,repeat)
    j=4*route_index+repeat
    keys, offsets, before, chosen=predictions(site)
    check_key(keys,j,r,repeat,obs)
    sl=slice(offsets[j],offsets[j+1])
    prior, pred=before[sl],chosen[sl]
    if run is not None:
        other, start, _, ids=predictions(site,str(run))
        # A user may have evaluated just this one station.
        idx=np.flatnonzero((other[:,0]==r['id']) & (other[:,1]==str(repeat)))
        if len(idx)!=1:raise ValueError("Selected run does not cover this walk")
        h=int(idx[0])
        check_key(other,h,r,repeat,obs)
        prior,pred=pred,ids[start[h]:start[h+1]]
    with _LOCK:
        g=load_graph(site)
        gr=grader(site)
        ref=gr.prepare(r)
        q=gr.score(ref,pred)
        a=gr.score(ref,prior)
    out=dict(id=r['id'],t=values(t),truth=values(r['xy']),floor=values(r['floor']),
             height=values(r['height']),paid=values(r['paid']), raw=points(raw),
             pressure=values(p),steps=values(steps),events=values(r['events']),
             fixes=[[int(i),float(z.real),float(z.imag),float(b)]
                    for i,z,b in zip(fixes['index'],fixes['z'],fixes['acc'])])
    for name,ix in [('base',prior),('estimate',pred)]:
        safe=np.maximum(ix,0)
        out[name]=points(np.where(ix<0,complex(np.nan,np.nan),g['xy'][safe]))
        out[name+'Floor']=values(np.where(ix<0,np.nan,g['floor'][safe]))
        out[name+'Height']=values(np.where(ix<0,np.nan,g['height'][safe]))
    for name in ('along','lateral','hit','same','corridor','known','valid','use'):
        out[name]=values(q[name])
        out['base'+name[0].upper()+name[1:]]=values(a[name])
    return out
