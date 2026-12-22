"""Share decision trees without locations, source dictionaries, or raw radio vectors."""
import json
from pathlib import Path
import numpy as np
from survey_align.export import KEYS
from .validate import HERE,checksum,load,verify,YEARS,fitted
from .orbit_fit import model_path


def path(yr,name):
    if yr not in YEARS or name not in ('full','orbit'):raise ValueError('Unknown weight set')
    return HERE/(name+'_'+yr+'.npz')


def verify_asset(yr,name):
    if name=='full':
        value=json.loads((HERE/'training.json').read_text('utf8'))[yr]['models']['full']['sha256']
    else:value=json.loads((HERE/'orbit_train.json').read_text('utf8'))[yr]['sha256']
    dest=path(yr,name)
    if checksum(dest)!=value:raise ValueError('Weight integrity error')
    m=load(dest)
    if set(m)!=set(KEYS) or any(a.dtype.kind not in 'fiub' or not np.isfinite(a).all() for a in m.values()):
        raise ValueError('Invalid model')
    return m


def export(yr,name):
    src=fitted(yr,name) if name=='full' else model_path(yr)
    dst=path(yr,name)
    weights=load(src)
    if set(weights)!=set(KEYS):raise ValueError('Unexpected content')
    if not dst.exists():np.savez_compressed(dst,**weights)
    m=verify_asset(yr,name)
    for k in KEYS:np.testing.assert_array_equal(weights[k],m[k])
    return dict(sha256=checksum(dst),trees=len(m['start']),size=dst.stat().st_size)


if __name__=='__main__':
    verify(HERE/'release.json',{y:{k:export(y,k) for k in ('full','orbit')} for y in YEARS})
