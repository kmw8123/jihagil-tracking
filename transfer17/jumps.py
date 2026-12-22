"""Audit source switches on the three no-gyro development records only."""
import json
import numpy as np
from .combined import Classifier
from .run import HERE, ROOT, verify, checksum, read_local, geometry, evaluate, tables, xy
from magnetic_backup.run import predict, observations, speed, signals
from heading_drift.stable import stable


def check(path, valid, t, t0, start):
    # The candidate applies the existing 3 m/s bound AFTER selecting the source.
    fixed = stable(path, t, t0, start)
    delta = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)
    jumps = delta > 3.
    counters = dict(to_gps=int((jumps & valid[:-1] & ~valid[1:]).sum()),
                    from_gps=int((jumps & ~valid[:-1] & valid[1:]).sum()),
                    within_source=int((jumps & (valid[:-1] == valid[1:])).sum()),
                    after=int((np.linalg.norm(np.diff(fixed[:, :2], axis=0), axis=1) > 3.).sum()))
    assert np.array_equal(fixed[:, 2], path[:, 2], equal_nan=True)
    assert np.array_equal(np.isnan(fixed), np.isnan(path))
    return fixed, counters


def main():
    lock = {f:checksum(ROOT/f) for f in ('transfer17/jumps.py','transfer17/combined.json',
            'magnetic_backup/run.py','magnetic_backup/sensors.py','heading_drift/stable.py')}
    verify(HERE/'jump_lock.json', lock)
    info = json.loads((HERE/'combined.json').read_text())
    models = [Classifier('field'), Classifier('field_rss')]
    aux = dict(signals())
    before, after, counts = [], [], {}
    for site in ('CAR','UJIUB'):
        g, links, _ = geometry([(r['POSI'],r['PRES']) for _,r in read_local('train',site)])
        for name, r in read_local('validation',site):
            if len(r['GYRO']): continue
            y = r.pop('POSI')
            t, tracks = predict(r,aux[name],y[0].copy(),g,links,models)
            raw = tracks['field_rss']
            valid = observations(r['ACCE'], *aux[name], t)[-1] & speed(r['ACCE'],t)[1]
            ref = complex(*xy(y[:1],g['origin'])[0])
            fixed, counts[name] = check(raw,valid,t,y[0,0],ref)
            before.append(evaluate(t,raw,y,g['origin']))
            after.append(evaluate(t,fixed,y,g['origin']))
    result = dict(counts=counts,before=tables(np.vstack(before)),after=tables(np.vstack(after)))
    assert result['before'] == info['scores']['no_gyro']
    assert len(counts) == 3
    result['original_jumps'] = sum(v[k] for v in counts.values() for k in ('to_gps','from_gps','within_source'))
    assert result['original_jumps'] <= info['jumps_over_3m']
    print(result,flush=True)
    verify(HERE/'jumps.json',result)


if __name__ == '__main__':
    main()
