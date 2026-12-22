"""Export only fitted tree parameters. Survey coordinates stay in the external cache."""
import json
import numpy as np
from .fit import HERE,YEARS,path,checksum,load,verify

KEYS=('start','feature','threshold','left','right','votes','cls','rowptr','shape','mask','keep')


def release(yr):
    if yr not in YEARS:raise ValueError('Not a fitted site')
    m=load(HERE/f'grid_{yr}.npz')
    if set(m)!=set(KEYS) or any(x.dtype.kind not in 'fiub' or not np.isfinite(x).all() for x in m.values()):
        raise ValueError('Unknown parameter')
    return m


def export(yr):
    f=path(yr,'align')
    expected=json.loads((HERE/'training.json').read_text('utf8'))[yr]['models']['align']['hash']
    if checksum(f)!=expected:raise ValueError('External model mismatch')
    original=load(f)
    out=HERE/f'grid_{yr}.npz'
    if not out.exists():np.savez_compressed(out,**{k:original[k] for k in KEYS})
    model=release(yr)
    for k in KEYS:np.testing.assert_array_equal(model[k],original[k])
    return dict(sha256=checksum(out),cells=int(model['shape'][1]),trees=len(model['start']))


if __name__=='__main__':
    verify(HERE/'release.json',{yr:export(yr) for yr in YEARS})
