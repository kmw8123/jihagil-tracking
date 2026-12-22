"""Score all markers after all four fixed forecasts have been verified."""
import numpy as np
from . import survey as sv, release, compare, seal, forecast


def forecasts():
    _,token = seal.check()
    home = forecast.folder(token)
    manifest = home/'commitment.json'
    meta = sv.train.jsonfile(manifest)
    if meta['seal']!=token or len(meta['files'])!=len(release.ASSIGNMENT):
        raise ValueError('All recordings must be forecast before scoring')
    items = {}
    for i in release.ASSIGNMENT:
        p = forecast.target(home,i)
        if sv.train.digest(p)!=meta['files'].get(p.name):
            raise ValueError('Prediction commitment changed')
        with np.load(p,allow_pickle=False) as f:
            record = dict(f)
        t,start,origin = (record.pop(k) for k in ('t','start','origin'))
        if set(record)!=set(compare.METHODS):
            raise ValueError('Incomplete display set')
        np.testing.assert_allclose(t,start[0]+.5*np.arange(1,len(t)+1),atol=1.e-7,rtol=0.)
        items[i] = t,start,origin,record
    return items,token,sv.train.digest(manifest)


def main():
    items,token,stamp = forecasts()
    rows = []
    with sv.data() as archive:
        for i,(t,start,origin,views) in items.items():
            route,handset,count = release.ASSIGNMENT[i]
            _,gt = release.names(i)
            with archive.open(gt) as f:
                y = np.array([release.parse(line,origin) for line in f if line.strip()])
            if (len(y)!=count or not np.array_equal(y[0],start) or
                np.any(np.diff(y[:,0])<0)):
                raise ValueError('Unexpected checkpoint count, order or launch')
            rows.append((route,handset,t,origin,views,y))
    result = compare.grade(rows)
    if any(s['references']!=210 for s in result['scores'].values()) or seal.check()[1]!=token:
        raise ValueError('Checkpoint total or protocol changed')
    doc = dict(seal=token,commitment=stamp,**result)
    target = sv.HERE/'result.json'
    if target.exists() and sv.train.jsonfile(target)!=doc:
        raise ValueError('Do not replace a published evaluation')
    sv.train.dump(target,doc)


if __name__=='__main__':
    main()
