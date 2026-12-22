"""Share fitted numeric forests only, without survey grids, identifiers or observations."""
import json
import numpy as np
from survey_align.export import KEYS
from wifi_history.fit import YEARS,external
from .prepare import HERE,ROOT,verify,load,checksum


def released(yr,name,*,export=False):
    if yr not in YEARS or name not in ('keep_summary','orbit'):raise ValueError('Unreleased model')
    f=HERE/f'wifi_{yr}_{name}.npz'
    src=json.loads((ROOT/'wifi_history/training.json').read_text('utf8'))
    digest=src[yr]['models'][name]['digest']
    if export:
        z=external(yr,name)
        if checksum(z)!=digest:raise ValueError('External model mismatch')
        data=load(z)
    else:
        if checksum(f)!=digest:raise ValueError('Released model mismatch')
        data=load(f)
    if set(data)!=set(KEYS) or any(v.dtype.kind not in 'fiub' or not np.isfinite(v).all() for v in data.values()):
        raise ValueError('Unknown parameter')
    if export:
        if not f.exists():f.write_bytes(z.read_bytes())
        return released(yr,name)
    return data


def manifest(export=False):
    result={}
    for yr in YEARS:
        for name in ('keep_summary','orbit'):
            d=released(yr,name,export=export)
            f=HERE/f'wifi_{yr}_{name}.npz'
            result[f.name]=dict(sha256=checksum(f),cells=int(d['shape'][1]),trees=len(d['start']))
    result['model.npz']=dict(sha256=checksum(HERE/'model.npz'))
    return result


if __name__=='__main__':
    verify(HERE/'release.json',manifest(export=True))
