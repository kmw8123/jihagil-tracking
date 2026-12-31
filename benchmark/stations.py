"""Read-only, local station adapters. Ground truth never comes from the static map file."""
from hashlib import sha256
import gzip
from functools import lru_cache
import json
from pathlib import Path
import numpy as np

stations = ('gangnam', 'ddp', 'wangsimni')
ROOT = Path(__file__).resolve().parents[1] / 'benchmarks' / 'stations'


def _get(site, tag):
    if site not in stations:
        raise ValueError('Unknown station')
    with gzip.open(ROOT / site / f'{tag}.json.gz', 'rt', encoding='utf8') as fp:
        return json.load(fp)


def load_map(site):
    """Only static geometry, in metres. Levels G=0, B1=-1, 2F=2."""
    obj = _get(site, 'map')
    return {k:np.asarray(obj[k], dtype='d').reshape(-1, cols)
            for k,cols in [('points',4),('links',8),('vertical',4),('levels',2)]} | {
                'heights':np.asarray(obj['heights'], dtype='d')}


def walks(site):
    """Ground-truth simulation. Pressure and steps are noiseless, not phone data."""
    for record in _get(site, 'truth'):
        a = np.asarray(record['values'], dtype='d')
        events = np.asarray(record['events'], dtype='i8').reshape(-1,4)
        yield dict(id=record['id'], t=a[:,0], xy=a[:,1:3], floor=a[:,3], paid=a[:,4],
                   height=a[:,5], delta=a[:,6:8], pressure=a[:,8], events=events)

def read_edges(site):
    if site not in stations:raise ValueError('Unknown station')
    path=ROOT/site/'walk.json.gz'
    with gzip.open(path,'rt',encoding='utf8') as h:doc=json.load(h)
    digest=sha256((ROOT/site/'map.json.gz').read_bytes()).hexdigest()
    if doc['info']['site']!=site or doc['info']['sha']!=digest:
        raise ValueError('Stale geometry or graph')
    return doc

@lru_cache(maxsize=3)
def load_graph(site):
    """Coordinates x+z*j in metres. Every edge is listed once (u<v), usable in both directions."""
    m=load_map(site)
    d=read_edges(site)
    ids=np.asarray(d['indices'],np.int32)
    z=np.asarray(d['zones'],np.int8)
    e=np.asarray(d['edges'],np.int32)
    from .walls import mask
    e=e[~mask(site,m,ids,e)]
    # Avoid isolated nearest neighbours stranding a hypothesis on a fixture.
    used=np.zeros(len(ids),bool)
    used[e]=True
    ids=ids[used]
    z=z[used]
    e=(np.cumsum(used,dtype=np.int32)-1)[e]
    p=m['points'][ids]
    xy=p[:,0]+1j*p[:,1]
    return dict(xy=xy, floor=p[:,2].astype(np.int16), paid=p[:,3].astype(np.int8),
                height=m['heights'][ids], edges=e, zone=z, row=ids,
                weight=abs(xy[e[:,0]]-xy[e[:,1]]))
